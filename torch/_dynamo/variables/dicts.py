"""
Dictionary-related variable tracking classes for PyTorch Dynamo.

This module implements variable tracking for different types of dictionary-like objects:
- Regular Python dictionaries (dict)
- Ordered dictionaries (collections.OrderedDict)
- Default dictionaries (collections.defaultdict)
- Dictionary views (keys and values)

These classes are responsible for tracking dictionary operations during graph compilation,
maintaining proper guards for dictionary mutations and key existence checks. They handle
dictionary creation, modification, key/value access, and view operations while ensuring
correct behavior in the compiled code through appropriate guard installation.

The implementation uses a special HashableTracker wrapper to handle
dictionary keys while preserving proper aliasing semantics. Set-related classes live
in sets.py.
"""

import collections
import functools
import gc
import sys
import types
import weakref
from collections.abc import Callable, Iterator
from typing import Any, cast, NoReturn, TYPE_CHECKING, Union

import torch
from torch._guards import Guard, Source, TracingContext
from torch.utils._pytree import MappingKey

from .. import graph_break_hints, polyfills, variables
from ..bytecode_transformation import (
    create_call_function,
    create_call_method,
    create_dup_top,
    create_instruction,
)
from ..exc import (
    handle_observed_exception,
    ObservedAttributeError,
    ObservedTypeError,
    raise_observed_exception,
    raise_type_error,
    unimplemented,
    Unsupported,
    UserError,
)
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..source import (
    AttrSource,
    ConstantSource,
    ConstDictKeySource,
    DictGetItemSource,
    GenericAttrSource,
    GlobalSource,
    is_constant_source,
    is_from_local_source,
    TypeDictSource,
)
from ..utils import (
    _item_debug_repr,
    check_positional,
    cmp_name_to_op_mapping,
    common_constant_types,
    dict_items,
    dict_keys,
    dict_values,
    frozendict_proxy_memo,
    get_fake_value,
    istype,
    lazily_unpack,
    set_example_value,
    specialize_symnode,
    tracked_repr,
    unpack_iterable,
)
from .base import (
    AttributeMutationExisting,
    AttributeMutationNew,
    AttrMutationKind,
    GetSet,
    Method,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    ValueMutationNew,
    VariableTracker,
)
from .constant import ConstantVariable
from .hashable import HashableTracker, is_hashable
from .object_protocol import (
    _is_method_type,
    binary_op,
    generic_getattr,
    generic_getitem,
    generic_hash_impl,
    generic_is_true,
    generic_richcompare_bool,
    generic_setitem,
    generic_str,
    guarded_type_name,
    mro_attr_source,
    mro_lookup,
    pyanydict_check,
    pyanydict_checkexact,
    pydict_check,
    pyfrozendict_check,
    pyfrozendict_checkexact,
    pysequence_contains,
    repr_guard,
    type_is_immutable,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.side_effects import SideEffects
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from .functions import UserFunctionVariable


# [Adding a new supported class within the keys of ConstDictVariable]
# - Implement tp_hash_impl(self, tx) on the VariableTracker subclass (or rely on the
#   base class default which uses get_real_python_backed_value())
# - Implement tp_richcompare_impl() for key equality


def _get_literal_key(key: VariableTracker) -> Any:
    # Inspect lazy keys without realizing classes or other nonliteral objects.
    if isinstance(key, variables.LazyVariableTracker) and not key.is_realized():
        value = key.original_value()
    elif key.is_python_constant():
        value = key.as_python_constant()
    else:
        return NO_SUCH_SUBOBJ
    return value if ConstantVariable.is_literal(value) else NO_SUCH_SUBOBJ


def _contains_nan(value: Any, seen: set[int] | None = None) -> bool:
    if type(value) in (tuple, frozenset):
        if seen is None:
            seen = set()
        if id(value) in seen:
            return False
        seen.add(id(value))
        return any(_contains_nan(item, seen) for item in value)
    return type(value) in (float, complex) and value != value


def _guard_nan_key(key: VariableTracker, *, site_orig: str | None = None) -> None:
    # CONSTANT_MATCH accepts distinct NaNs, but dictionary lookups depend
    # on their identity, including NaNs nested inside tuple keys.
    if key.source and _contains_nan(_get_literal_key(key)):
        install_guard(
            key.make_guard(GuardBuilder.ID_MATCH),
            recompile_hint=(
                f"`{site_orig or key.source.name}` requires a recompile: "
                "the NaN-containing key changed identity. Distinct NaN instances can "
                "hash differently because CPython uses object identity."
            ),
        )


def _resolve_last_flag(tx: "InstructionTranslatorBase", flag: VariableTracker) -> bool:
    # CPython resolves `last` with PyObject_IsTrue; generic_is_true mirrors that
    # (constants, nb_bool, __len__, truthy). A SymBool flag is guarded and
    # specialized. Truthiness that cannot be resolved at trace time graph
    # breaks loudly instead of silently defaulting to True.
    result = generic_is_true(tx, flag)
    if isinstance(result, variables.SymNodeVariable):
        try:
            return bool(result.evaluate_expr())
        except UserError:
            pass
    elif result.is_python_constant():
        return result.as_python_constant()
    unimplemented(
        gb_type="OrderedDict move_to_end/popitem with non-constant last",
        context="OrderedDict.move_to_end/popitem",
        explanation=(
            "Dynamo cannot determine the truthiness of the `last` argument "
            "at trace time. CPython resolves `last` with PyObject_IsTrue and "
            "the truthiness decides which end of the OrderedDict to operate "
            f"on. Flag type: {flag.python_type_name()}."
        ),
        hints=[
            "Pass a compile-time constant for the `last` argument.",
            *graph_break_hints.SUPPORTABLE,
        ],
    )


def _is_set_or_dictview(obj: VariableTracker) -> bool:
    """PyAnySet_Check(other) || PyDictViewSet_Check(other)"""
    try:
        t = obj.python_type()
    except NotImplementedError:
        return False
    return issubclass(t, (set, frozenset, dict_keys, dict_items))


def _uses_dict_storage(
    tx: "InstructionTranslatorBase", mapping: "ConstDictVariable | FrozenDictVariable"
) -> bool:
    # CPython merges stored entries only when the iterator slot is dict_iter.
    if not isinstance(mapping, variables.UserDefinedObjectVariable):
        return not isinstance(mapping, OrderedDictVariable)
    iterator = (
        torch._frozendict.__iter__
        if isinstance(mapping, FrozenDictVariable)
        else dict.__iter__
    )
    effects = tx.output.side_effects
    if effects.store_attr_mutations:
        cls = VariableTracker.build(
            tx, mapping.python_type(), mapping.cls_source, realize=True
        )
        if isinstance(cls, variables.UserDefinedClassVariable):
            owner = cls.pending_setattr_owner(tx, "__iter__")
            if owner is not None:
                return cls.pending_mro_value(tx, owner, "__iter__") is iterator
    if mapping.cls_source and not is_constant_source(mapping.cls_source):
        slot = mro_attr_source(
            tx, mapping.python_type(), mapping.cls_source, "__iter__"
        )
        if slot:
            install_guard(slot.make_guard(GuardBuilder.ID_MATCH))
    return mro_lookup(mapping.python_type(), "__iter__") is iterator


class ConstDictVariable(VariableTracker):  # noqa: RVT001
    # PyDict_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L4825
    _cpython_type = dict

    CONTAINS_GUARD = GuardBuilder.DICT_CONTAINS
    NOT_CONTAINS_GUARD = GuardBuilder.DICT_NOT_CONTAINS

    _nonvar_fields = {
        "_checking_python_constant",
        # Reachability has to match what codegen emits, and codegen only
        # ever emits self.items (removals set should_reconstruct_all rather
        # than being recorded here). This is a construction-time snapshot,
        # read only for keys that are still in self.items, so traversing it
        # would make removed elements look reachable.
        "original_items",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        items: dict[VariableTracker, VariableTracker]
        | dict[HashableTracker, VariableTracker],
        **kwargs: Any,
    ) -> None:
        # .clone() pass these arguments in kwargs but they're recreated a few
        # lines below
        if "original_items" in kwargs:
            kwargs.pop("original_items")
        if "should_reconstruct_all" in kwargs:
            kwargs.pop("should_reconstruct_all")
        if "_checking_python_constant" in kwargs:
            kwargs.pop("_checking_python_constant")

        super().__init__(**kwargs)

        Hashable = HashableTracker

        # Keys will just be HashableTrackers when cloning, in any other case they'll be VariableTrackers
        if not all(
            isinstance(x, (VariableTracker, Hashable))
            and isinstance(v, VariableTracker)
            for x, v in items.items()
        ):
            raise AssertionError(
                "All keys must be VariableTracker or HashableTracker "
                "and all values must be VariableTracker"
            )

        def make_hashable(
            key: Union[VariableTracker, "HashableTracker"],
        ) -> "HashableTracker":
            return key if isinstance(key, Hashable) else Hashable(key)

        items_cls = cast(type, self._cpython_type)
        storage_cls = dict if items_cls is collections.defaultdict else items_cls
        self.items: dict[HashableTracker, VariableTracker]
        if storage_cls is collections.OrderedDict and isinstance(
            items, collections.OrderedDict
        ):
            # Preserve storage and linked order without hashing twice.
            storage = cast(
                dict[VariableTracker | HashableTracker, VariableTracker], items
            )
            keys: dict[int, HashableTracker] = {}
            self.items = collections.OrderedDict()
            for key, value in dict.items(storage):
                keys[id(key)] = wrapped = make_hashable(key)
                self.items[wrapped] = value
            for key in items:
                self.items.move_to_end(keys[id(key)])
        else:
            self.items = storage_cls({make_hashable(x): v for x, v in items.items()})
        # need to reconstruct everything if the dictionary is an intermediate value
        # or if a pop/delitem was executed
        self.should_reconstruct_all = (
            not is_from_local_source(self.source) if self.source else True
        )
        self.original_items = {key.vt: value for key, value in self.items.items()}
        # Re-entrancy guard for is_python_constant against self-referential
        # dicts. Both forms re-enter this same instance's is_python_constant, so
        # a per-instance flag suffices.
        self._checking_python_constant = False

    def as_proxy(self) -> dict[Any, Any]:
        return {k.vt.as_proxy(): v.as_proxy() for k, v in self.items.items()}

    def debug_repr(self) -> str:
        items: list[str] = []
        for k, v in self.items.items():
            key_str = _item_debug_repr(k.vt)
            val_str = _item_debug_repr(v)
            items.append(f"{key_str}: {val_str}")
        return "{" + ", ".join(items) + "}"

    def is_python_constant(self) -> bool:
        # Avoid the base implementation, which probes as_python_constant() and
        # thus rebuilds a real dict, re-hashing the keys (wrong for keys with a
        # side-effecting __hash__).  Check element constness directly instead.
        # Re-entrancy guard: a self-referential dict would otherwise recurse
        # forever. A cyclic dict is not a flat python constant; return False so
        # reconstruct handles the cycle.
        if self._checking_python_constant:
            return False
        self._checking_python_constant = True
        try:
            return all(
                k.vt.is_python_constant() and v.is_python_constant()
                for k, v in self.items.items()
            )
        finally:
            self._checking_python_constant = False

    def as_python_constant(self) -> dict[Any, Any]:
        # Keys may still be lazy, and an empty input is constant: guard before materializing.
        self.install_dict_keys_match_guard(
            recompile_hint=(
                "This guard was installed by internal Dynamo tracing. Please "
                "see the user stack trace to find the traced user call "
                "resulting in this guard installation. Dynamo materialized the "
                "dictionary as a Python constant; a new key could otherwise be "
                "omitted from the constant or reconstructed dictionary."
            )
        )
        return {
            k.vt.as_python_constant(): v.as_python_constant()
            for k, v in self.items.items()
        }

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/v3.13.3/Objects/dictobject.c#L3033-L3110
        name = strip_local_scope(self.source.name) if self.source else "dict"
        ConstDictVariable.install_dict_order_guard(
            self,
            tx,
            recompile_hint=(
                f"`repr({name})` was evaluated during tracing; its text includes "
                "insertion order. Reordering the same entries changes the required "
                "string even when each named value still matches. If possible, "
                "format those keys explicitly instead of calling repr(d)."
            ),
        )
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "{...}")
            storage = (
                self.items.items()
                if isinstance(self.items, SideEffectsProxyDict)
                else dict.items(self.items)
            )
            items = [
                f"{tracked_repr(tx, cast(HashableTracker, key).vt)}: {tracked_repr(tx, value)}"
                for key, value in storage
            ]
        return VariableTracker.build(tx, "{" + ", ".join(items) + "}")

    def keys_as_python_constant(self) -> dict[Any, VariableTracker]:
        self.install_dict_keys_match_guard(
            recompile_hint=(
                "This guard was installed by internal Dynamo tracing. Please "
                "see the user stack trace to find the traced user call "
                "resulting in this guard installation. Dynamo materialized "
                "this dictionary's keys to select the entries handled by "
                "compiled code; a new key would be missed."
            )
        )
        return {k.vt.as_python_constant(): v for k, v in self.items.items()}

    def python_type(self) -> type:
        return dict

    def __contains__(self, vt: VariableTracker) -> bool:
        if not isinstance(vt, VariableTracker):
            raise AssertionError(f"Expected VariableTracker, got {type(vt)}")
        # Use is_hashable as a side-effect-free pre-check.  We can't catch
        # ObservedTypeError from HashableTracker because it modifies
        # tx.exn_vt_stack as a side effect.
        if not is_hashable(vt):
            return False
        key = HashableTracker(vt)
        return key in self.items and not isinstance(
            self.items[key], variables.DeletedVariable
        )

    def call_tree_map_branch(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "UserFunctionVariable",
        map_fn: VariableTracker,
        rest: list[VariableTracker],
        tree_map_kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`tree_map(..., {name})` visited entries in insertion order while "
                "tracing. Reordering the same entries can change the callback "
                "sequence or order-dependent effects even when each named value "
                "still matches. The guard is conservative even for an "
                "order-independent callback; if possible, write the operations "
                'for those keys explicitly, such as `fn(d["a"])` instead of '
                "iterating the dictionary."
            ),
        )
        other_dicts: list[ConstDictVariable] = []
        for candidate in rest:
            candidate = candidate.realize()
            if not isinstance(candidate, ConstDictVariable) or len(
                candidate.items
            ) != len(self.items):
                return self._tree_map_fallback(
                    tx, tree_map_fn, map_fn, rest, tree_map_kwargs
                )
            other_dicts.append(candidate)

        new_items_hashed = type(self.items)()
        for key_tracker, value in self.items.items():
            sibling_leaves: list[VariableTracker] = []
            for candidate in other_dicts:
                try:
                    sibling_leaves.append(candidate.items[key_tracker])
                except KeyError:
                    return self._tree_map_fallback(
                        tx, tree_map_fn, map_fn, rest, tree_map_kwargs
                    )
            new_items_hashed[key_tracker] = value.call_tree_map(
                tx,
                tree_map_fn,
                map_fn,
                sibling_leaves,
                tree_map_kwargs,
            )

        updated_original_items = {
            key_tracker.vt: new_items_hashed[key_tracker]
            for key_tracker in new_items_hashed
        }

        return self.clone(
            items=new_items_hashed,
            original_items=updated_original_items,
            should_reconstruct_all=True,
            source=None,
            mutation_type=ValueMutationNew(),
        )

    def call_tree_map_with_path_branch(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "UserFunctionVariable",
        map_fn: VariableTracker,
        rest: list[VariableTracker],
        tree_map_kwargs: dict[str, VariableTracker],
        keypath: tuple[Any, ...],
    ) -> VariableTracker:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`tree_map_with_path(..., {name})` built key paths and visited "
                "entries in insertion order while tracing. Changed keys or order "
                "require a new path and callback sequence. The guard is conservative "
                "even for path- and order-independent callbacks; if possible, write "
                'the operations for those keys explicitly, such as `fn(d["a"])` '
                "instead of iterating the dictionary."
            ),
        )
        other_dicts: list[ConstDictVariable] = []
        for candidate in rest:
            candidate = candidate.realize()
            if not isinstance(candidate, ConstDictVariable) or len(
                candidate.items
            ) != len(self.items):
                return self._tree_map_with_path_fallback(
                    tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
                )
            other_dicts.append(candidate)

        new_items_hashed = type(self.items)()
        for key_tracker, value in self.items.items():
            sibling_leaves: list[VariableTracker] = []
            for candidate in other_dicts:
                try:
                    sibling_leaves.append(candidate.items[key_tracker])
                except KeyError:
                    return self._tree_map_with_path_fallback(
                        tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
                    )
            key_const = key_tracker.vt.as_python_constant()
            child_keypath = keypath + (MappingKey(key_const),)
            new_items_hashed[key_tracker] = value.call_tree_map_with_path(
                tx,
                tree_map_fn,
                map_fn,
                sibling_leaves,
                tree_map_kwargs,
                child_keypath,
            )

        updated_original_items = {
            key_tracker.vt: new_items_hashed[key_tracker]
            for key_tracker in new_items_hashed
        }

        return self.clone(
            items=new_items_hashed,
            original_items=updated_original_items,
            should_reconstruct_all=True,
            source=None,
            mutation_type=ValueMutationNew(),
        )

    def len(self) -> int:
        return sum(
            not isinstance(x, variables.DeletedVariable) for x in self.items.values()
        )

    def has_new_items(self) -> bool:
        return self.should_reconstruct_all or any(
            self.is_new_item(self.original_items.get(key.vt), value)
            for key, value in self.items.items()
        )

    def is_new_item(
        self, value: VariableTracker | None, other: VariableTracker
    ) -> bool:
        # compare the id of the realized values if both values are not lazy VTs
        if value and value.is_realized() and other.is_realized():
            return id(value.realize()) != id(other.realize())
        return id(value) != id(other)

    def reconstruct_kvs_into_new_dict(self, codegen: "PyCodegen") -> None:
        # Build a dictionary that contains the keys and values.
        num_args = 0
        for key, value in self.items.items():
            # We can safely call realize() here as it won't introduce any new guards
            item = self.original_items.get(key.vt)
            if self.is_new_item(item, value) or self.should_reconstruct_all:
                codegen(key.vt)
                codegen(value)
                num_args += 1
        codegen.append_output(create_instruction("BUILD_MAP", arg=num_args))

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self._contains_self_reference() and self.source is None:
            codegen.extend_output(
                [
                    create_instruction("BUILD_MAP", arg=0),
                    create_dup_top(),
                ]
            )
            codegen.add_cache(self)
            self.reconstruct_kvs_into_new_dict(codegen)
            codegen.append_output(create_instruction("DICT_UPDATE", arg=1))
        else:
            # Non-self-referential: use simple codegen
            self.reconstruct_kvs_into_new_dict(codegen)

    def reconstruct_pycode(self, codegen) -> str:
        if self._contains_self_reference():
            raise NotImplementedError
        return f"{{{', '.join(f'{k.vt.reconstruct_pycode(codegen)}: {v.reconstruct_pycode(codegen)}' for k, v in self.items.items())}}}"

    def getitem_const_raise_exception_if_absent(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        key = self._lookup_key(
            tx,
            arg,
            site_orig=(
                f"{self.source.name if self.source else 'dict'}["
                f"{arg.source.name if arg.source else 'key'}]"
            ),
        )
        value = self.items.get(key)
        # The deletion marker is explicit; `isinstance` would realize lazy values.
        if value is None or type(value) is variables.DeletedVariable:
            self.install_dict_contains_guard(
                tx,
                key,
                key_present=False,
                recompile_hint=(
                    f"`{self.source.name if self.source else 'dict'}[key]` traced KeyError "
                    "for an absent key; a newly present key must return its value instead."
                ),
            )
            raise_observed_exception(KeyError, tx, args=[arg])
        return value

    def getitem_const(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        key = HashableTracker(arg)
        if key not in self.items:
            msg = f"Dictionary key {arg.value} not found during tracing"  # type: ignore[attr-defined]
            unimplemented(
                gb_type="key not found in dict",
                context=f"Key {arg.value}",  # type: ignore[attr-defined]
                explanation=msg,
                hints=[
                    "Check if the key exists in the dictionary before accessing it.",
                    *graph_break_hints.USER_ERROR,
                ],
            )
        return self.items[key]

    def maybe_getitem_const(self, arg: VariableTracker) -> VariableTracker | None:
        key = HashableTracker(arg)
        if key not in self.items:
            return None
        return self.items[key]

    def realize_key_vt(self, key: HashableTracker) -> None:
        # Symbolic equality already realizes stored keys. The identity shortcut
        # can leave a matched key lazy; find it without repeating user comparisons.
        original_value = key.vt.get_real_python_backed_value()
        if original_value is NO_SUCH_SUBOBJ:
            return
        for original_key in self.original_items:
            if (
                isinstance(original_key, variables.LazyVariableTracker)
                and not original_key.is_realized()
                and original_key.original_value() is original_value
            ):
                original_key.realize()
                break

    def install_dict_keys_match_guard(
        self, *, recompile_hint: str | None = None
    ) -> None:
        if self.source and not is_constant_source(self.source):
            if recompile_hint is None:
                recompile_hint = (
                    "This guard was installed by internal Dynamo tracing. "
                    "Please see the user stack trace to find the traced user "
                    "call resulting in this guard installation. Dynamo recorded "
                    "the dictionary's complete key set rather than rediscovering "
                    "keys on each call; a new key could otherwise be omitted "
                    "from a result or mutation replay."
                )
            install_guard(
                self.make_guard(GuardBuilder.DICT_KEYS_MATCH),
                recompile_hint=recompile_hint,
            )

    def install_dict_order_guard(
        self, tx: "InstructionTranslatorBase", *, recompile_hint: str | None = None
    ) -> None:
        if self.source and not is_constant_source(self.source):
            self.install_dict_keys_match_guard(recompile_hint=recompile_hint)
            tx.output.guard_on_key_order.add(self.source)

    def install_dict_contains_guard(
        self,
        tx: "InstructionTranslatorBase",
        key: HashableTracker,
        *,
        key_present: bool | None = None,
        recompile_hint: str | None = None,
    ) -> None:
        # Key guarding - These are the cases to consider
        # 1) The dict has been mutated. In this case, we would have already
        # inserted a DICT_KEYS_MATCH guard, so we can skip.
        #
        # 2) The key is a literal or a sourceless constant. Guard membership.
        #
        # 3) The key is nonliteral and has a source.
        #   3a) key_present=True. Hashing and comparison already realize and
        #   guard the nonconstant keys used by a successful lookup.
        #   3b) key_present=False. There is no easy way to selectively apply this
        #   DICT_NOT_CONTAINS guard because our guard are represented via trees.
        #   Be conservative and add DICT_KEYS_MATCH guard.

        if not self.source:
            return

        if tx.output.side_effects.is_modified(self):
            return

        # Reuse a previous lookup result to avoid repeating key comparisons.
        # None means the caller has not looked up the key yet.
        arg = key.vt
        if key_present is None:
            value = self.items.get(key)
            key_present = (
                value is not None and type(value) is not variables.DeletedVariable
            )
        if _get_literal_key(arg) is not NO_SUCH_SUBOBJ or (
            arg.source is None and arg.is_python_constant()
        ):
            guard_fn = (
                type(self).CONTAINS_GUARD
                if key_present
                else type(self).NOT_CONTAINS_GUARD
            )
            install_guard(
                self.make_guard(
                    functools.partial(
                        guard_fn,
                        key=arg.as_python_constant(),
                    )
                ),
                recompile_hint=recompile_hint,
            )
        elif arg.source:
            if key_present:
                self.realize_key_vt(key)
            else:
                prefix = f"{recompile_hint} " if recompile_hint else ""
                self.install_dict_keys_match_guard(
                    recompile_hint=(
                        f"{prefix}Dynamo checks the complete key set when "
                        "the key is not present and its runtime source's value may "
                        "differ from the current trace time value; "
                        "therefore unrelated key changes can also trigger recompilation. "
                        "This overguarding may be addressable in dynamo."
                    )
                )

    def _lookup_key(
        self: "ConstDictVariable | FrozenDictVariable",
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        *,
        site_orig: str | None = None,
        container_name: str | None = None,
    ) -> HashableTracker:
        if (
            container_name == "frozendict"
            and isinstance(key.source, ConstDictKeySource)
            and key.python_type() is int
        ):
            # A hook ID can arrive via list(hooks.items()) or an intervening iterator.
            install_guard(key.source.make_guard(GuardBuilder.CONSTANT_MATCH))
        if (
            container_name == "frozendict"
            and key.source
            and not is_constant_source(key.source)
            and (value := FrozenDictVariable._nested_tuple_key(key)) is not None
        ):
            # Guard the whole immutable key. A replacement subtree can introduce
            # callbacks even when its elements compare equal to the original.
            install_guard(key.make_guard(GuardBuilder.ID_MATCH))
            return HashableTracker.from_stored_hash(key, hash(value))
        _guard_nan_key(key, site_orig=site_orig)
        try:
            return HashableTracker(key)
        except ObservedTypeError:
            if sys.version_info < (3, 14):
                raise
            error = tx.exn_vt_stack.get_raised_exception()
            message = generic_str(tx, error).as_python_constant()
            handle_observed_exception(tx)
            if container_name is None:
                container_name = "frozendict" if pyfrozendict_check(self) else "dict"
            raise_type_error(
                tx,
                f"cannot use '{key.python_qualified_name()}' "
                f"as a {container_name} key ({message})",
            )

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # dict_subscript: https://github.com/python/cpython/blob/62a6e898e01/Objects/dictobject.c#L3673-L3706
        # Unhashable key check happens inside HashableTracker (tp_hash_impl → TypeError).
        if not hasattr(self.python_type(), "__missing__"):
            return self.getitem_const_raise_exception_if_absent(tx, key)
        hashed = self._lookup_key(tx, key)
        value = self.items.get(hashed)
        if value is None or istype(value, variables.DeletedVariable):
            self.install_dict_contains_guard(tx, hashed, key_present=False)
            return self.call_method(tx, "__missing__", [key], {})
        return value

    def sq_contains_impl(
        self: "ConstDictVariable | FrozenDictVariable",
        tx: "InstructionTranslatorBase",
        item: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L4657-L4668
        key = self._lookup_key(
            tx,
            item,
            site_orig=(
                f"{item.source.name if item.source else 'key'} in "
                f"{self.source.name if self.source else 'dict'}"
            ),
        )
        entries = (
            self.storage.items if isinstance(self, FrozenDictVariable) else self.items
        )
        value = entries.get(key)
        contains = value is not None and type(value) is not variables.DeletedVariable
        if isinstance(self, ConstDictVariable):
            self.install_dict_contains_guard(tx, key, key_present=contains)
        return VariableTracker.build(tx, contains)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import DictIterator

        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`{name}` was iterated during tracing, so Dynamo can emit a fixed "
                "sequence of per-key work. Reordering the same entries can change "
                "that sequence even when each named value still matches. If "
                "possible, write the operations for those keys explicitly, such as "
                '`fn(d["a"])` instead of iterating the dictionary.'
            ),
        )
        return DictIterator.create(self.items)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from . import DictBuiltinVariable

        temp_dict_vt = DictBuiltinVariable.call_custom_dict(tx, dict, *args, **kwargs)
        tx.output.side_effects.mutation(self)
        self.items.update(temp_dict_vt.items)  # type: ignore[attr-defined]
        return ConstantVariable.create(None)

    # NB - Both key and value are LazyVariableTrackers in the beginning. So,
    # we have to insert guards when a dict method is accessed. For this to be
    # simple, we are conservative and overguard. We skip the guard only for
    # get/__getitem__ because the key guard will be inserted by the
    # corresponding value VT. For __contains__, we add a DICT_CONTAINS guard.
    # But for all the other methods, we insert the DICT_KEYS_MATCH guard to be
    # conservative.

    def dict_items(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        ConstDictVariable.install_dict_order_guard(
            self,
            tx,
            recompile_hint=(
                f"`{name}.items()` created a view during tracing, and a consumer "
                "can be unrolled in insertion order. Reordering the same entries "
                "can change order-dependent results even though every named value "
                "still matches. This check is installed when the view is created, "
                "even for an unused or order-independent consumer; if possible, "
                "write the operations for those keys explicitly, such as "
                '`fn(d["a"])` instead of iterating the dictionary. dynamic=True '
                "does not make dictionary order dynamic."
            ),
        )
        return DictItemsVariable.create(
            self, storage_order=isinstance(self, OrderedDictVariable)
        )

    def dict_keys(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        ConstDictVariable.install_dict_order_guard(
            self,
            tx,
            recompile_hint=(
                f"`{name}.keys()` created a view during tracing, and a consumer "
                "can become a fixed sequence of per-key operations. Reordering "
                "the same keys can change that sequence while named-value checks "
                "still pass. The check is installed when the view is created, even "
                "for an unused or order-independent consumer; if possible, write "
                'the operations for those keys explicitly, such as `fn(d["a"])` '
                "instead of iterating the dictionary. dynamic=True does not make "
                "dictionary order dynamic."
            ),
        )
        return DictKeysVariable.create(self)

    def dict_values(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        ConstDictVariable.install_dict_order_guard(
            self,
            tx,
            recompile_hint=(
                f"`{name}.values()` created a view during tracing, and a consumer "
                "can be unrolled in insertion order. Reordering the same entries "
                "can change order-dependent results even though each value still "
                "matches under its original key. The check is installed when the "
                "view is created, even for an unused or order-independent "
                "consumer; if possible, write the operations for those keys "
                'explicitly, such as `fn(d["a"])` instead of iterating the '
                "dictionary. dynamic=True does not make dictionary order dynamic."
            ),
        )
        return DictValuesVariable.create(self)

    def _new_dict(
        self, items: dict[HashableTracker, VariableTracker]
    ) -> "ConstDictVariable":
        # items is already hashed (e.g. self.items.copy()), same as the
        # "cloning" case ConstDictVariable.__init__ documents/supports.
        return type(self)(items, mutation_type=ValueMutationNew())

    def dict_copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.python_type() is not collections.OrderedDict and not _uses_dict_storage(
            tx, self
        ):
            result = ConstDictVariable({}, mutation_type=ValueMutationNew())
            if self.items:
                result.dict_update(tx, [self], {}, is_copy=True)
            return result
        self.install_dict_keys_match_guard(
            recompile_hint=(
                f"`{self.source.name if self.source else 'dict'}.copy()` requires "
                "the key-set check to exactly match as the dict is captured at "
                "trace time."
            )
        )
        return self._new_dict(self.items.copy())

    def dict_get(
        self: "ConstDictVariable | FrozenDictVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, "get", len(args), 1, 2)
        key = self._lookup_key(
            tx,
            args[0],
            site_orig=(
                f"{self.source.name if self.source else 'dict'}.get("
                f"{args[0].source.name if args[0].source else 'key'}"
                f"{', default' if len(args) == 2 else ''})"
            ),
        )
        value = self.items.get(key)
        if value is not None and type(value) is not variables.DeletedVariable:
            return value
        if isinstance(self, ConstDictVariable):
            self.install_dict_contains_guard(
                tx,
                key,
                key_present=False,
                recompile_hint=(
                    f"`{self.source.name if self.source else 'dict'}.get("
                    f"key{', default' if len(args) == 2 else ''})` traced "
                    f"{'the default' if len(args) == 2 else 'None'} for an absent key; "
                    "a newly present key must return its value instead."
                ),
            )
        return args[1] if len(args) == 2 else ConstantVariable.create(None)

    def dict_pop(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        check_positional(tx, "pop", len(args), 1, 2)
        if not self.items and not isinstance(self, OrderedDictVariable):
            self.install_dict_keys_match_guard(
                recompile_hint=(
                    f"`{self.source.name if self.source else 'dict'}.pop("
                    f"key{', default' if len(args) == 2 else ''})` traced "
                    f"{'the default' if len(args) == 2 else 'KeyError'} for an "
                    "empty plain dictionary without hashing the key. This "
                    "overguarding may be addressable in Dynamo."
                )
            )
            if len(args) == 1:
                raise_observed_exception(KeyError, tx, args=[args[0]])
            return args[1]
        # OrderedDict.pop uses PyObject_Hash, including for an empty mapping.
        site_orig = (
            f"{self.source.name if self.source else 'dict'}.pop("
            f"{args[0].source.name if args[0].source else 'key'}"
            f"{', default' if len(args) == 2 else ''})"
        )
        if isinstance(self, OrderedDictVariable):
            _guard_nan_key(args[0], site_orig=site_orig)
            key = HashableTracker(args[0])
        else:
            key = self._lookup_key(tx, args[0], site_orig=site_orig)
        # A __dict__ deletion marker is already absent; do not record another
        # attribute mutation (which may be forbidden inside a HOP).
        is_proxy = isinstance(self.items, SideEffectsProxyDict)
        if is_proxy:
            value = self.items.get(key)
        else:
            try:
                # Authorize before the single lookup removes a tracked entry.
                if (
                    self
                    not in tx.output.side_effects.ignore_mutation_on_these_variables
                ):
                    tx.output.side_effects.check_allowed_side_effect(self)
            except Unsupported:
                # A missing key is a read, even when mutation is forbidden.
                value = self.items.get(key)
                if value is not None:
                    raise
            else:
                value = self.items.pop(key, None)
        if value is None or type(value) is variables.DeletedVariable:
            # missing item, return the default value. Install no DICT_CONTAINS guard.
            self.install_dict_contains_guard(
                tx,
                key,
                key_present=False,
                recompile_hint=(
                    f"`{self.source.name if self.source else 'dict'}.pop("
                    f"key{', default' if len(args) == 2 else ''})` traced "
                    f"{'the default' if len(args) == 2 else 'KeyError'} "
                    "without removing an entry; encountering this key in the dict "
                    "requires a recompile to remove the entry and return its value."
                ),
            )
            if len(args) == 1:
                # if default is not given, raise KeyError
                raise_observed_exception(KeyError, tx, args=[args[0]])
            return args[1]
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        if is_proxy:
            del self.items[key]
        return value

    def dict_popitem(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        # dict.popitem() takes no args (arity enforced by MethodFlags NOARGS).
        # OrderedDict.popitem(last=) is handled by OrderedDictVariable.call_method.
        if not self.items:
            raise_observed_exception(
                KeyError,
                tx,
                args=[
                    "popitem(): dictionary is empty",
                ],
            )
        k, v = self.items.popitem()
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        return variables.TupleVariable([k.vt, v])

    def dict_clear(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        self.items.clear()
        return ConstantVariable.create(None)

    def dict_update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        *,
        container_name: str | None = None,
        is_copy: bool = False,
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        # Mirrors CPython PyDict_Merge: if arg has keys(), iterate keys and
        # __getitem__; else treat arg as iterable of (key, value) pairs.
        # kwargs are always merged on top.
        # ref: https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Objects/dictobject.c#L3571
        name = strip_local_scope(self.source.name) if self.source else "dict"
        if self.should_reconstruct_all:
            self.install_dict_order_guard(
                tx,
                recompile_hint=(
                    f"`{name}.update()` replays a destination already marked for "
                    "full reconstruction. Dynamo clears and rebuilds it from traced "
                    "entries, so both the key set and order must match; otherwise "
                    "unrelated keys can be dropped or the rebuilt order can be "
                    "stale. Keeping the same keys in the same order avoids this "
                    "failure."
                ),
            )
        else:
            self.install_dict_keys_match_guard(
                recompile_hint=(
                    f"`{name}.update()` recorded its starting key set because a "
                    "dictionary replay can rebuild the destination. Without it, an "
                    "unrelated key added after tracing could be dropped. The "
                    "complete-key-set check is conservative when this update only "
                    "needs to replay changed entries. Keeping the same key set "
                    "avoids this failure."
                )
            )
        check_positional(tx, "update", len(args), 0, 1)
        if args or kwargs:
            tx.output.side_effects.mutation(self)
        if args:
            other = args[0]
            # dict_update_arg probes keys before merging. Copies enter dict_merge directly.
            custom = isinstance(
                other,
                (
                    variables.UserDefinedObjectVariable,
                    MappingProxyVariable,
                    OrderedDictVariable,
                ),
            )
            if is_copy or not custom:
                has_keys = True
            else:
                # A HASATTR guard would run the getter again.
                try:
                    generic_getattr(tx, other, "keys")
                    has_keys = True
                except ObservedAttributeError:
                    tx.exn_vt_stack.clear_current_exception()
                    has_keys = False
            if isinstance(other, NNModuleHooksDictVariable):
                other.guard_frozen_operand(tx)
            if (
                isinstance(other, FrozenDictVariable)
                and has_keys
                and _uses_dict_storage(tx, other)
            ):
                self.items.update(other.items)
            elif (
                has_keys
                and isinstance(other, ConstDictVariable)
                and _uses_dict_storage(tx, other)
            ):
                # NB - Guard on all the keys of the other dict to ensure
                # correctness.
                other_name = (
                    strip_local_scope(other.source.name) if other.source else "dict"
                )
                other.install_dict_order_guard(
                    tx,
                    recompile_hint=(
                        f"`{other_name}` was the incoming mapping for "
                        f"`{name}.update()`; Dynamo enumerated its keys while "
                        "tracing to generate the concrete merge writes. A newly "
                        "added incoming key would otherwise be omitted. Keeping "
                        "the same incoming keys in the same order avoids this "
                        "failure."
                    ),
                )
                self.items.update(other.items)
            elif custom and has_keys:
                keys = generic_getattr(tx, other, "keys").call_function(tx, [], {})
                entries = unpack_iterable(tx, keys)
                if isinstance(keys, DictKeysVariable) and isinstance(
                    keys.dv_dict, OrderedDictVariable
                ):
                    # PyMapping_Keys materializes the ordered view first. Its
                    # iterator hashes each key to locate the linked node.
                    for key in entries:
                        generic_hash_impl(tx, key)
                for key in entries:
                    value = generic_getitem(tx, other, key)
                    self.items[
                        self._lookup_key(tx, key, container_name=container_name)
                    ] = value
            else:
                for idx, item in enumerate(lazily_unpack(tx, other)):
                    pair = unpack_iterable(tx, item)
                    if len(pair) != 2:
                        raise_observed_exception(
                            ValueError,
                            tx,
                            args=[
                                "dictionary update sequence element "
                                f"#{idx} has length {len(pair)}; 2 is required"
                            ],
                        )
                    key = self._lookup_key(tx, pair[0], container_name=container_name)
                    self.items[key] = pair[1]
        for k, v in kwargs.items():
            self.items[HashableTracker(VariableTracker.build(tx, k))] = v
        return ConstantVariable.create(None)

    def dict_setdefault(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        check_positional(tx, "setdefault", len(args), 1, 2)
        if (
            isinstance(self, OrderedDictVariable)
            and self.python_type() is not collections.OrderedDict
        ):
            # `OrderedDict_setdefault_impl` dispatches every operation for subclasses.
            contains = pysequence_contains(tx, self, args[0])
            if generic_is_true(tx, contains).as_python_constant():
                return generic_getitem(tx, self, args[0])
            value = args[1] if len(args) == 2 else ConstantVariable.create(None)
            generic_setitem(tx, self, args[0], value)
            return value
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_keys_match_guard(
            recompile_hint=(
                f"`{name}.setdefault()` specialized on whether the requested key "
                "was present, then recorded the corresponding return value and "
                "dictionary writeback. The complete-key-set check also protects "
                "unrelated entries, so an unrelated key change can recompile even "
                "when the requested key did not change. Keeping the same key set "
                "avoids this failure."
            )
        )
        key = self._lookup_key(
            tx,
            args[0],
            site_orig=(
                f"{self.source.name if self.source else 'dict'}.setdefault("
                f"{args[0].source.name if args[0].source else 'key'}"
                f"{', default' if len(args) == 2 else ''})"
            ),
        )
        value = self.items.get(key)
        if value is not None and type(value) is not variables.DeletedVariable:
            return value
        else:
            if len(args) == 1:
                x = ConstantVariable.create(None)
            else:
                x = args[1]
            tx.output.side_effects.mutation(self)
            if isinstance(self, OrderedDictVariable):
                # OrderedDict.setdefault looks up, then hashes again to insert.
                key = HashableTracker(args[0])
            self.items[key] = x
            return x

    def dict_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # dict.__reversed__: reverse insertion-order key iterator.
        # Not a C-level slot, so it lives in tp_methods rather than call_method.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c (dict___reversed___impl)
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`reversed({name})` materialized the reverse key sequence during "
                "tracing, and its consumer can become a fixed reverse sequence of "
                "operations. Reordering the same entries changes that sequence "
                "even when every named value still matches. If possible, write the "
                'operations for those keys explicitly, such as `fn(d["a"])` '
                "instead of reversing the dictionary."
            ),
        )
        reversed_keys: list[VariableTracker] = [
            k.vt for k in reversed(list(self.items.keys()))
        ]
        return variables.ListIteratorVariable(
            reversed_keys, mutation_type=ValueMutationNew()
        )

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/dictobject.c#L5252-L5273
    tp_methods = {
        "__contains__": Method.from_slot(sq_contains_impl),
        "__getitem__": Method.from_slot(mp_subscript_impl),
        "items": Method(dict_items),
        "keys": Method(dict_keys),
        "values": Method(dict_values),
        "copy": Method(dict_copy),
        "clear": Method(dict_clear),
        "get": Method(dict_get),
        "pop": Method(dict_pop),
        "popitem": Method(dict_popitem),
        "update": Method(dict_update),
        "setdefault": Method(dict_setdefault),
        "__reversed__": Method(dict_reversed),
    }

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"Unpacking `{name}` assigned traced key positions to outputs or "
                "targets. The same keys in a new order produce different "
                "positions and can select different work, even though each named "
                "value still matches. If possible, assign those keys explicitly, "
                'such as `a = d["a"]` instead of unpacking the dictionary.'
            ),
        )
        return [x.vt for x in self.items]

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/dictobject.c#L4643-L4658
        if isinstance(other, FrozenDictVariable):
            return FrozenDictVariable.nb_or_impl(
                other, tx, self, not reverse, allow_identity_shortcut=False
            )
        self_, other_ = (other, self) if reverse else (self, other)
        if pydict_check(self_) and pydict_check(other_):
            # dict.__or__ copies and merges via internal helpers, bypassing a
            # subclass's overridden copy/update.
            new = cast(
                ConstDictVariable, ConstDictVariable.dict_copy(self_, tx, [], {})
            )
            ConstDictVariable.dict_update(new, tx, [other_], {})
            return new
        return ConstantVariable.create(NotImplemented)

    def nb_inplace_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/dictobject.c#L4660-L4667
        # dict.__ior__ merges via the internal helper, bypassing a subclass's
        # overridden update.
        ConstDictVariable.dict_update(self, tx, [other], {})
        return self

    def mp_ass_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c (dict_ass_sub)
        if not self.is_mutable():
            return super().mp_ass_subscript_impl(tx, key, value)

        # value=None signals delete (CPython NULL sentinel).
        name = strip_local_scope(self.source.name) if self.source else "dict"
        if value is None:
            self.install_dict_keys_match_guard(
                recompile_hint=(
                    f"`del {name}[key]` requires the complete starting key set "
                    "because Dynamo replays deletion by clearing and rebuilding "
                    "the dictionary from traced survivors. Without it, an "
                    "unrelated key added after tracing could be dropped or a "
                    "traced survivor removed at runtime could reappear. Keeping "
                    "the same key set avoids this failure."
                )
            )
        else:
            self.install_dict_keys_match_guard(
                recompile_hint=(
                    f"`{name}[key] = value` uses a complete key-set guard due to "
                    "dynamo side effect replay tracking. This guard ensures the "
                    "resulting dict has the correct key order. The write itself "
                    "may be replayable with narrower key-presence checks, so Dynamo may be able to support "
                    "assignment-specific guards in the future. Keeping the same "
                    "key set avoids this failure."
                )
            )
        site_orig = (
            f"{self.source.name if self.source else 'dict'}["
            f"{key.source.name if key.source else 'key'}]"
        )
        site_orig = f"del {site_orig}" if value is None else f"{site_orig} = value"
        if isinstance(self, OrderedDictVariable):
            _guard_nan_key(key, site_orig=site_orig)
            hkey = HashableTracker(key)
        else:
            hkey = self._lookup_key(tx, key, site_orig=site_orig)
        tx.output.side_effects.mutation(self)
        if value is None:
            if isinstance(self.items, SideEffectsProxyDict) and hkey not in self.items:
                raise_observed_exception(KeyError, tx, args=[key])
            try:
                del self.items[hkey]
            except KeyError:
                raise_observed_exception(KeyError, tx, args=[key])
            self.should_reconstruct_all = True
        else:
            self.items[hkey] = value
        return ConstantVariable.create(None)

    def mp_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """Mapping length for dict objects."""
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_keys_match_guard(
            recompile_hint=(
                f"`len({name})` was replaced with the entry count seen while "
                "tracing. Dynamo checks the complete key set to keep that count "
                "valid, so replacing one key with another can recompile even when "
                "the length is unchanged. Keeping the same key set avoids this "
                "failure."
            )
        )
        return VariableTracker.build(tx, len(self.items))

    def clone(self, **kwargs: Any) -> VariableTracker:
        self.install_dict_keys_match_guard(
            recompile_hint=(
                "This guard was installed by internal Dynamo tracing. Please "
                "see the user stack trace to find the traced user call "
                "resulting in this guard installation. An internal dict clone "
                "uses traced keys to build the cloned dict in a compiled call; "
                "new keys would be missed without this guard."
            )
        )
        return super().clone(**kwargs)

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # dict_richcompare: https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L4198
        # Only supports eq/ne; returns NotImplemented for ordering.
        from .builder import SourcelessBuilder

        if op not in ("__eq__", "__ne__"):
            return ConstantVariable.create(NotImplemented)
        if isinstance(other, FrozenDictVariable):
            return FrozenDictVariable.tp_richcompare_impl(self, tx, other, op)
        # Unwrap UserDefinedDictVariable to its base ConstDictVariable.
        # This is correct because CPython's dict_equal operates on the
        # internal C struct directly (ma_used, dk_entries, _Py_dict_lookup)
        # -- it never calls __getitem__ or __len__ on dict subclasses.
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L4125-L4185
        if not isinstance(other, ConstDictVariable):
            return ConstantVariable.create(NotImplemented)
        eq_result = SourcelessBuilder.create(tx, polyfills.dict___eq__).call_function(
            tx, [self, other], {}
        )
        if op == "__ne__":
            return VariableTracker.build(tx, not eq_result.as_python_constant())
        return eq_result

    def tp_getattro_impl(self, tx: "InstructionTranslatorBase", name: str):
        # DictGuardManager does not support getattr_manager for plain dicts,
        # so AttrSource chains through a dict source break guard creation.
        # Return CallMethodVariable directly for methods, bypassing the
        # MRO walk in object_generic_getattr that would create that chain.
        type_attr = mro_lookup(self.python_type(), name)
        if type_attr is not NO_SUCH_SUBOBJ and _is_method_type(type_attr):
            return variables.CallMethodVariable(self, name)
        return super().tp_getattro_impl(tx, name)


class OrderedDictVariable(ConstDictVariable):  # noqa: RVT001
    _cpython_type = collections.OrderedDict
    # self.items is actually a collections.OrderedDict at runtime for this
    # class (see ConstDictVariable.__init__'s storage_cls), which is what
    # gives move_to_end/popitem(last=) below their real backing storage.
    items: "collections.OrderedDict[HashableTracker, VariableTracker]"  # pyrefly: ignore[bad-override]

    def tp_getattro_impl(self, tx: "InstructionTranslatorBase", name: str):
        # A skipped graph call can trace its callee separately. Treating instance
        # state as absent there would silently select getattr's default.
        if self.source and (
            name == "keys" or mro_lookup(self.python_type(), name) is NO_SUCH_SUBOBJ
        ):
            if isinstance(self.source, ConstantSource):
                namespace = vars(tx.output.global_scope[self.source.source_name])
                if name in namespace:
                    return VariableTracker.build(tx, namespace[name])
                return super().tp_getattro_impl(tx, name)
            attrs = AttrSource(self.source, "__dict__")
            namespace = tx.output.resolve_source_value(attrs)
            if name == "keys":
                if name in namespace:
                    return VariableTracker.build(
                        tx, namespace[name], DictGetItemSource(attrs, name)
                    )
                install_guard(
                    attrs.make_guard(
                        functools.partial(GuardBuilder.DICT_NOT_CONTAINS, key=name)
                    )
                )
                return super().tp_getattro_impl(tx, name)
            if namespace:
                unimplemented(
                    gb_type="OrderedDict instance attribute lookup",
                    context=name,
                    explanation="Dynamo cannot model this lookup on an OrderedDict with instance attributes.",
                    hints=["Read the attribute outside the compiled function."],
                    skip_frame=True,
                )
            install_guard(attrs.make_guard(GuardBuilder.SEQUENCE_LENGTH))
        return super().tp_getattro_impl(tx, name)

    def install_dict_order_guard(
        self, tx: "InstructionTranslatorBase", *, recompile_hint: str | None = None
    ) -> None:
        super().install_dict_order_guard(tx, recompile_hint=recompile_hint)
        if self.source and not is_constant_source(self.source):
            if recompile_hint is None:
                name = strip_local_scope(self.source.name)
                recompile_hint = (
                    f"`{name}`'s OrderedDict traversal was traced as a fixed "
                    "sequence; an earlier move_to_end() can change linked order "
                    "without changing the base key set."
                )
            install_guard(
                self.make_guard(GuardBuilder.ORDERED_DICT_ORDER_MATCH),
                recompile_hint=recompile_hint,
            )

    # OrderedDict-exclusive C methods, declared like CPython's odict tp_methods.
    # move_to_end is odict-only; popitem honors last= (vs dict's LIFO popitem).
    # OrderedDict exposes no tp_getset / tp_members.
    # https://github.com/python/cpython/blob/v3.13.0/Objects/odictobject.c

    def python_type(self) -> type:
        return collections.OrderedDict

    def reduce_ex(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        from .iter import OrderedDictItemsIterator

        if type(self) is not OrderedDictVariable or not self.is_python_constant():
            return None

        if self.source and not is_constant_source(self.source):
            instance_dict = AttrSource(self.source, "__dict__")
            effects = tx.output.side_effects
            # A pending write to another input dict could alias self.__dict__
            # on a cache hit, even if the inputs did not alias during tracing.
            if tx.output.resolve_source_value(instance_dict) or any(
                var is not self
                and isinstance(var, ConstDictVariable)
                and var.source is not None
                and effects.is_modified(var)
                for var in effects.id_to_variable.values()
            ):
                unimplemented(
                    gb_type="Copying an OrderedDict with instance attributes",
                    context="OrderedDict.__reduce_ex__",
                    explanation="The OrderedDict has instance attributes, or a pending dictionary write could have modified them. Dynamo cannot preserve this state when tracing the copy.",
                    hints=["Copy the OrderedDict outside the compiled region."],
                )
            name = strip_local_scope(self.source.name)
            install_guard(
                instance_dict.make_guard(GuardBuilder.SEQUENCE_LENGTH),
                recompile_hint=(
                    f"`{name}.__dict__` was empty when `{name}.__reduce_ex__()` "
                    "was traced. The empty-instance-state guard prevents a "
                    "reconstructed OrderedDict from silently omitting an attribute "
                    "added later."
                ),
            )
            self.install_dict_order_guard(
                tx,
                recompile_hint=(
                    f"`{name}.__reduce_ex__()` recorded the OrderedDict iterator "
                    "and reconstruction sequence in traced entry order. Reordering "
                    "the same entries must reconstruct the new sequence rather "
                    "than reuse the old constant result. Keeping traversal order "
                    "stable avoids this failure."
                ),
            )

        reduced = self.as_python_constant().__reduce_ex__(args[0].as_python_constant())
        return variables.TupleVariable(
            [VariableTracker.build(tx, item) for item in reduced[:-1]]
            + [OrderedDictItemsIterator.create(self.items)]
        )

    def move_to_end(
        self: "OrderedDictVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.source:
            unimplemented(
                gb_type="Input OrderedDict linked-order mutation",
                context="OrderedDict.move_to_end",
                explanation="Dynamo does not yet replay linked order for input OrderedDicts.",
                hints=[],
            )
        self.install_dict_keys_match_guard()
        tx.output.side_effects.mutation(self)
        if args[0] not in self:
            raise_observed_exception(KeyError, tx)

        last = True
        if len(args) == 2:
            last = _resolve_last_flag(tx, args[1])
        if "last" in kwargs:
            last = _resolve_last_flag(tx, kwargs["last"])

        self.items.move_to_end(HashableTracker(args[0]), last=last)
        return ConstantVariable.create(None)

    def popitem(
        self: "OrderedDictVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not self.items:
            raise_observed_exception(
                KeyError, tx, args=["popitem(): dictionary is empty"]
            )

        last = True
        if len(args) == 1:
            last = _resolve_last_flag(tx, args[0])
        if "last" in kwargs:
            last = _resolve_last_flag(tx, kwargs["last"])

        k, v = self.items.popitem(last=last)
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        return variables.TupleVariable([k.vt, v])

    def ordered_items(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        self.install_dict_order_guard(tx)
        return DictItemsVariable.create(self)

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/odictobject.c#L1378-L1403
    tp_methods = {
        "items": Method(ordered_items),
        "__reduce_ex__": Method(reduce_ex),
        "move_to_end": Method(move_to_end),
        "popitem": Method(popitem),
    }

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # odict_richcompare: https://github.com/python/cpython/blob/v3.13.0/Objects/odictobject.c#L1595-L1625
        # Runs dict_richcompare first; only an OrderedDict on both sides adds
        # the key-order check, so dict.__eq__(od1, od2) stays order-insensitive.
        result = super().tp_richcompare_impl(tx, other, op)
        if op not in ("__eq__", "__ne__") or not isinstance(other, OrderedDictVariable):
            return result
        if result.as_python_constant() is (op == "__ne__"):
            return result
        self.install_dict_order_guard(tx)
        other.install_dict_order_guard(tx)
        keys_equal = list(self.items) == list(other.items)
        return ConstantVariable.create(keys_equal is (op == "__eq__"))

    def as_python_constant(self) -> "collections.OrderedDict[Any, Any]":
        return collections.OrderedDict(super().as_python_constant())

    @staticmethod
    def _ordered_dict_repr(items: list[tuple[str, str]]) -> str:
        if not items:
            return "OrderedDict()"
        if sys.version_info >= (3, 12):
            return (
                "OrderedDict({"
                + ", ".join(f"{key}: {value}" for key, value in items)
                + "})"
            )
        return (
            "OrderedDict(["
            + ", ".join(f"({key}, {value})" for key, value in items)
            + "])"
        )

    def debug_repr(self) -> str:
        items = [(k.vt.debug_repr(), v.debug_repr()) for k, v in self.items.items()]
        return self._ordered_dict_repr(items)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # Python < 3.12 uses the historical list-of-pairs form, while 3.12+
        # uses dict-style formatting.
        # https://github.com/python/cpython/blob/v3.13.3/Objects/odictobject.c#L1385-L1418
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`repr({name})` was evaluated during tracing using OrderedDict "
                "linked traversal order. An earlier move_to_end() can change that "
                "order without changing the base key set, so reusing the old string "
                "would be incorrect. If possible, format those keys explicitly "
                "instead of calling repr(d)."
            ),
        )
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "...")
            items = [
                (tracked_repr(tx, key.vt), tracked_repr(tx, value))
                for key, value in self.items.items()
            ]
        return VariableTracker.build(tx, self._ordered_dict_repr(items))

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # OrderedDict.__or__/__ror__ preserve the OrderedDict type, unlike
        # dict.__or__ which returns a plain dict for a subclass operand.
        # ref: https://github.com/python/cpython/blob/3.13/Lib/collections/__init__.py#L327-L339
        if not pyanydict_check(other):
            return ConstantVariable.create(NotImplemented)
        # odict_or calls the receiver's constructor and bypasses its update override.
        left, right = (other, self) if reverse else (self, other)
        cls = VariableTracker.build(tx, type).call_function(tx, [self], {})
        new = cls.call_function(tx, [left], {})
        if not isinstance(new, ConstDictVariable):
            raise_observed_exception(
                SystemError, tx, args=["bad argument to internal function"]
            )
        if isinstance(new, variables.UserDefinedDictVariable):
            # odict_update bypasses update(), but writes through PyObject_SetItem.
            keys = generic_getattr(tx, right, "keys").call_function(tx, [], {})
            for key in lazily_unpack(tx, keys):
                generic_setitem(tx, new, key, generic_getitem(tx, right, key))
        else:
            ConstDictVariable.dict_update(new, tx, [right], {})
        return new

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # emit `OrderedDict(constructed_dict)`
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(collections),
                    codegen.create_load_attr("OrderedDict"),
                ]
            )
        )
        if self._contains_self_reference() and self.source is None:
            codegen.extend_output(
                [
                    *create_call_function(0, False),
                    create_dup_top(),
                ]
            )
            codegen.add_cache(self)

            codegen.append_output(create_dup_top())
            codegen.load_method("update")
            self.reconstruct_kvs_into_new_dict(codegen)
            codegen.extend_output(
                [
                    *create_call_method(1),
                    create_instruction("POP_TOP"),
                ]
            )
        else:
            self.reconstruct_kvs_into_new_dict(codegen)
            codegen.extend_output(create_call_function(1, False))

    def reconstruct_pycode(self, codegen) -> str:
        raise NotImplementedError


def _rebuild_namedtuple(
    cls: type[tuple[Any, ...]], items: list[Any], state: dict[str, Any] | None = None
) -> tuple[Any, ...]:
    # Reconstruct the tuple storage without replaying a user constructor.
    result = tuple.__new__(cls, items)
    if state is not None:
        object.__setattr__(result, "__dict__", state)
    return result


def _rebuild_ordered_dict(
    order: tuple[int, ...],
    state: dict[str, Any] | None,
    items: tuple[tuple[Any, Any], ...],
) -> collections.OrderedDict[Any, Any]:
    mapping = collections.OrderedDict(items)
    if state is not None:
        mapping.__dict__ = state
    for position in order:
        mapping.move_to_end(items[position][0])
    return mapping


class FrozenDictVariable(VariableTracker):
    # `frozendict` is not a `dict`; keep it separate from mutable dict fast paths.
    if torch._has_frozendict:
        _cpython_type = torch._frozendict

    def __init__(
        self,
        items: dict[VariableTracker, VariableTracker]
        | dict[HashableTracker, VariableTracker]
        | None = None,
        *,
        storage: ConstDictVariable | None = None,
        reconstruction_unsafe: bool | None = None,
        key_guards: tuple[Guard, ...] = (),
        member_guards: tuple[Guard, ...] = (),
        cached_hash: tuple[int, bool] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.cached_hash = cached_hash
        self.key_guards = key_guards
        self.member_guards = member_guards
        self.raw_storage = (
            storage if storage is not None else ConstDictVariable(items or {})
        )
        self.reconstruction_unsafe = (
            self._has_user_hash([key.vt for key in self.items])
            if reconstruction_unsafe is None
            else reconstruction_unsafe
        )

    @staticmethod
    def create(
        storage: "ConstDictVariable | FrozenDictVariable",
    ) -> "FrozenDictVariable":
        if isinstance(storage, FrozenDictVariable):
            return FrozenDictVariable(
                storage=storage.storage, member_guards=storage.member_guards
            )
        return FrozenDictVariable(storage=storage)

    @staticmethod
    def _has_intrinsic_hash(value_type: type) -> bool:
        # Mutable types can change __hash__; module instances can change __class__.
        return (
            type_is_immutable(value_type)
            and not issubclass(value_type, types.ModuleType)
            and mro_lookup(value_type, "__hash__") is object.__hash__
        )

    @staticmethod
    def _has_unsafe_hash(value: Any) -> bool:
        seen = set()
        pending = [value]
        while pending:
            item = pending.pop()
            if id(item) in seen:
                continue
            seen.add(id(item))
            kind = type(item)
            if kind is tuple or kind is frozenset:
                pending.extend(item)
            elif torch._has_frozendict and kind is torch._frozendict:
                for pair in torch._frozendict.items(item):
                    pending.extend(pair)
            elif not (
                type_is_immutable(kind)
                and (
                    any(kind is literal for literal in common_constant_types)
                    or FrozenDictVariable._has_intrinsic_hash(kind)
                )
            ):
                # Mutable types, including enums, can change their stored hashes.
                return True
        return False

    @staticmethod
    def _nested_tuple_key(key: VariableTracker) -> tuple[Any, ...] | None:
        # A shared tuple can have exponentially many paths to its leaves. Keep
        # it lazy when hashing and reconstruction cannot invoke user code.
        if (
            isinstance(key, variables.LazyVariableTracker)
            and not key.is_realized()
            and type(value := key.original_value()) is tuple
            and any(type(item) is tuple for item in value)
            and ConstantVariable.is_literal(value)
            and not FrozenDictVariable._has_unsafe_hash(value)
        ):
            return value
        return None

    @staticmethod
    def _has_user_hash(value: Any, *, check_history: bool = False) -> bool:
        found = False

        def visit(item: VariableTracker) -> None:
            nonlocal found
            if (
                not check_history
                and FrozenDictVariable._nested_tuple_key(item) is not None
            ):
                return
            item = item.realize()
            if isinstance(
                item,
                (
                    variables.UserDefinedObjectVariable,
                    variables.UserDefinedClassVariable,
                ),
            ):
                found |= not FrozenDictVariable._has_intrinsic_hash(item.python_type())
            elif isinstance(item, ConstantVariable):
                found |= FrozenDictVariable._has_unsafe_hash(item.value)
                if check_history:
                    _guard_nan_key(item)
            elif check_history and isinstance(item, variables.PythonModuleVariable):
                found = True
            elif check_history and isinstance(item, variables.TensorVariable):
                # Parameters inherit Tensor's identity hash. Only an override
                # can replay user code when rebuilding the tuple.
                found |= (
                    mro_lookup(item.python_type(), "__hash__")
                    is not torch.Tensor.__hash__
                )

        VariableTracker.visit(visit, value)
        return found

    def check_reconstruction(self) -> None:
        if self.reconstruction_unsafe:
            # Reconstructing at a graph break reruns user hashes; fall back for the whole frame.
            unimplemented(
                gb_type="Reconstructing frozendict with user-defined hashes",
                context=self.python_type_name(),
                explanation="Reconstruction cannot preserve stored key hashes or a cached container hash involving user-defined hash functions.",
                hints=["Keep this frozendict inside the compiled region."],
                skip_frame=True,
            )

    @property
    def storage(self) -> ConstDictVariable:
        if self.key_guards:
            install_guard(*self.key_guards)
            if not TracingContext.get().guards_context.skip_install:
                self.key_guards = ()
        return self.raw_storage

    @property
    def items(self) -> dict[HashableTracker, VariableTracker]:
        if self.member_guards:
            install_guard(*self.member_guards)
            if not TracingContext.get().guards_context.skip_install:
                self.member_guards = ()
        return self.storage.items

    def python_type(self) -> type:
        return cast(type, self._cpython_type)

    def is_python_constant(self) -> bool:
        return self.storage.is_python_constant()

    def as_python_constant(self) -> Any:
        return self.python_type()(self.storage.as_python_constant())

    def as_proxy(self) -> Any:
        if type(self) is not FrozenDictVariable:
            return super().as_proxy()
        memo = frozendict_proxy_memo.get()
        if memo is None:
            memo = {}
            frozendict_proxy_memo.set(memo)
        if memo is not False:
            return self.proxy_container(self, memo)
        memo = {}
        proxy = self.proxy_container(self, memo)
        self.guard_proxy_inputs(memo)
        return proxy

    @staticmethod
    def guard_proxy_inputs(
        memo: dict[int, tuple[VariableTracker, Source | None, torch.fx.Proxy | None]],
    ) -> None:
        # Distinct argument slots in separate calls may share an input.
        check = functools.partial(GuardBuilder.DISTINCT_INPUT, group=object())
        for _, source, _ in memo.values():
            if source and not is_constant_source(source):
                install_guard(source.make_guard(check))

    @staticmethod
    def unsupported_proxy_mapping() -> NoReturn:
        unimplemented(
            gb_type="Nested dictionary subclass in frozendict graph argument",
            context="frozendict proxy reconstruction",
            explanation="Rebuilding this mapping from its items would discard subclass state or replay key callbacks.",
            hints=["Call the function with this mapping outside the compiled region."],
            skip_frame=True,
        )

    @staticmethod
    def proxy_container(
        var: VariableTracker,
        memo: dict[int, tuple[VariableTracker, Source | None, torch.fx.Proxy | None]],
        existing: Any = NO_SUCH_SUBOBJ,
        *,
        sibling: bool = False,
    ) -> Any:
        from ..symbolic_convert import InstructionTranslator

        source = var.source
        var = var.realize() if existing is NO_SUCH_SUBOBJ else var.unwrap()
        if not istype(
            var,
            (
                FrozenDictVariable,
                ConstDictVariable,
                OrderedDictVariable,
                variables.DefaultDictVariable,
                variables.SliceVariable,
                variables.RangeVariable,
                variables.ListVariable,
                variables.TupleVariable,
                variables.NamedTupleVariable,
                variables.StructSequenceVariable,
                variables.SizeVariable,
            ),
        ) and not (
            type(var) is variables.UserDefinedDefaultDictVariable
            and var.python_type() is collections.defaultdict
        ):
            if isinstance(var, ConstDictVariable):
                FrozenDictVariable.unsupported_proxy_mapping()
            return var.as_proxy() if existing is NO_SUCH_SUBOBJ else existing

        state_source = None
        if isinstance(var, variables.NamedTupleVariable) and type.__dict__[
            "__dictoffset__"
        ].__get__(var.tuple_cls):
            if (
                (existing is not NO_SUCH_SUBOBJ or sibling)
                and source
                and not is_constant_source(source)
                and isinstance(
                    mro_lookup(var.tuple_cls, "__dict__"), types.GetSetDescriptorType
                )
                and not InstructionTranslator.current_tx().output.side_effects.has_pending_mutation(
                    var
                )
            ):
                state_source = GenericAttrSource(source, "__dict__")
            else:
                unimplemented(
                    gb_type="Namedtuple with instance storage in frozendict graph argument",
                    context=var.python_type_name(),
                    explanation="Rebuilding this namedtuple from its fields would discard its instance dictionary.",
                    hints=[
                        "Pass a namedtuple without an instance dictionary or call the function eagerly."
                    ],
                    skip_frame=True,
                )

        # Separate trackers can wrap the same immutable input at different sources.
        token: object = var
        if isinstance(var, variables.TupleVariable):
            if isinstance(var, variables.UserDefinedTupleVariable):
                if not isinstance(var.mutation_type, ValueMutationNew):
                    token = var.value
            elif var.original_tuple is not None:
                token = var.original_tuple
        elif isinstance(var, (variables.RangeVariable, variables.SliceVariable)):
            if var.original_value is not None:
                token = var.original_value
        if (
            token is not var
            and (type(token) is not tuple or token)
            and (not source or is_constant_source(source))
        ):
            tx = InstructionTranslator.current_tx()
            source = GlobalSource(tx.output.install_global_by_id("frozen_arg", token))
        key_id = id(token)
        if key_id in memo:
            _, owner_source, proxy = memo[key_id]
            if proxy is None:
                unimplemented(
                    gb_type="Cyclic frozendict graph argument",
                    context="frozendict proxy reconstruction",
                    explanation="FX cannot represent a container that contains itself in an argument.",
                    hints=[
                        "Call the function with this cyclic argument outside the compiled region."
                    ],
                    skip_frame=True,
                )
            if (
                source
                and owner_source
                and source != owner_source
                and not is_constant_source(source)
                and not is_constant_source(owner_source)
            ):
                check = functools.partial(
                    GuardBuilder.DUPLICATE_INPUT, source_b=owner_source
                )
                install_guard(source.make_guard(check))
            return proxy

        convert = FrozenDictVariable.proxy_container
        if sibling:
            convert = functools.partial(convert, sibling=True)
        if existing is not NO_SUCH_SUBOBJ and not isinstance(
            var,
            (
                OrderedDictVariable,
                variables.DefaultDictVariable,
                variables.NamedTupleVariable,
                variables.StructSequenceVariable,
                variables.SizeVariable,
                variables.SliceVariable,
                variables.RangeVariable,
            ),
        ):
            # Keep unrelated arguments inline and reuse their already converted leaves.
            if isinstance(var, ConstDictVariable):
                var.install_dict_order_guard(InstructionTranslator.current_tx())
                return {
                    convert(key.vt, memo, k): convert(value, memo, v)
                    for (key, value), (k, v) in zip(var.items.items(), existing.items())
                }
            if isinstance(var, (variables.ListVariable, variables.TupleVariable)):
                return type(existing)(
                    convert(item, memo, p) for item, p in zip(var.items, existing)
                )
            return existing

        # FX inlines container literals at each use. A constructor node has an identity
        # shared by all its users, including during fake execution.
        memo[key_id] = (var, source, None)
        tx = InstructionTranslator.current_tx()
        target: Callable[..., Any] = var.python_type()
        args: tuple[Any, ...]
        if isinstance(var, (variables.SliceVariable, variables.RangeVariable)):
            items = (
                var.tensor_items if isinstance(var, variables.SliceVariable) else None
            )
            args = tuple(convert(item, memo) for item in items or var.items)
        elif isinstance(var, (variables.ListVariable, variables.TupleVariable)):
            if isinstance(var, variables.TupleVariable):
                var.check_hash_cache()
            items = [convert(item, memo) for item in var.items]
            if isinstance(var, variables.NamedTupleVariable):
                cls = tx.output.register_static_attr_and_return_proxy(
                    "namedtuple_cls", var.tuple_cls
                )
                target, args = _rebuild_namedtuple, (cls, items)
                if state_source is not None:
                    state = VariableTracker.build(
                        tx, tx.output.resolve_source_value(state_source), state_source
                    )
                    args = (*args, convert(state, memo))
            else:
                args = (items,)
        elif isinstance(var, (ConstDictVariable, FrozenDictVariable)):
            if isinstance(var, FrozenDictVariable):
                var.check_reconstruction()
            else:
                var.install_dict_order_guard(tx)
            extra: tuple[Any, ...] = ()
            pairs = var.items.items()
            if isinstance(var, (OrderedDictVariable, variables.DefaultDictVariable)):
                if not all(
                    isinstance(key.vt.realize(), ConstantVariable)
                    for key in dict.__iter__(var.items)
                ):
                    FrozenDictVariable.unsupported_proxy_mapping()
                if isinstance(var, OrderedDictVariable):
                    attrs_proxy = None
                    if isinstance(var.source, ConstantSource):
                        namespace = vars(tx.output.global_scope[var.source.source_name])
                        if namespace:
                            attrs_proxy = convert(
                                VariableTracker.build(tx, namespace), memo
                            )
                    elif var.source and not is_constant_source(var.source):
                        attrs = AttrSource(var.source, "__dict__")
                        if tx.output.resolve_source_value(attrs):
                            FrozenDictVariable.unsupported_proxy_mapping()
                        install_guard(attrs.make_guard(GuardBuilder.SEQUENCE_LENGTH))
                    pairs = dict.items(var.items)
                    positions = {
                        id(key): i for i, key in enumerate(dict.__iter__(var.items))
                    }
                    order = tuple(positions[id(key)] for key in var.items)
                    if attrs_proxy is not None or any(
                        i != pos for i, pos in enumerate(order)
                    ):
                        target = _rebuild_ordered_dict
                        extra = (order, attrs_proxy)
                else:
                    factory = var.default_factory
                    if factory.is_constant_none():
                        extra = (None,)
                    elif isinstance(factory, variables.TypeVariable):
                        extra = (
                            tx.output.register_static_attr_and_return_proxy(
                                "default_factory", factory.as_python_constant()
                            ),
                        )
                    else:
                        FrozenDictVariable.unsupported_proxy_mapping()
            args = (
                *extra,
                tuple(
                    (convert(key.vt, memo), convert(value, memo))
                    for key, value in pairs
                ),
            )
        else:
            raise AssertionError(f"Unexpected frozendict proxy container: {type(var)}")
        proxy = tx.output.create_proxy("call_function", target, args, {})
        set_example_value(proxy.node, get_fake_value(proxy.node, tx))
        memo[key_id] = (var, source, proxy)
        return proxy

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return [key.vt for key in self.items]

    def reconstruct(self, codegen: "PyCodegen") -> None:
        self.check_reconstruction()
        codegen.add_push_null(
            lambda: codegen.load_import_from("builtins", "frozendict")
        )
        codegen(self.storage)
        codegen.extend_output(create_call_function(1, False))

    def mp_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return ConstantVariable.create(len(self.raw_storage.items))

    _lookup_key = ConstDictVariable._lookup_key

    def mp_subscript_impl(
        self, tx: "InstructionTranslatorBase", key: VariableTracker
    ) -> VariableTracker:
        hashed = self._lookup_key(tx, key)
        value = self.items.get(hashed)
        if value is None:
            if isinstance(self, variables.UserDefinedObjectVariable):
                result = self._maybe_call_special(tx, "__missing__", [key])
                if result is not None:
                    return result
            raise_observed_exception(KeyError, tx, args=[key])
        return value

    sq_contains_impl = ConstDictVariable.sq_contains_impl

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return DictKeysVariable.create(self).tp_iter_impl(tx)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return ConstantVariable.create(None)

    def frozen_keys(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return DictKeysVariable.create(self)

    def frozen_values(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return DictValuesVariable.create(self)

    def frozen_items(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return DictItemsVariable.create(self)

    def frozen_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return DictKeysVariable.create(self).dict_view_reversed(tx, args, kwargs)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # CPython's `frozendict_repr` wraps `anydict_repr_impl`, including cycles.
        content = ""
        if self.items:
            with repr_guard(self) as recursive:
                if recursive:
                    content = "{...}"
                else:
                    items = [
                        ": ".join((tracked_repr(tx, key.vt), tracked_repr(tx, value)))
                        for key, value in self.items.items()
                    ]
                    content = "{" + ", ".join(items) + "}"

        # CPython reads the raw type name after formatting the children.
        return VariableTracker.build(tx, f"{self.frozen_type_name(tx)}({content})")

    def frozen_type_name(self, tx: "InstructionTranslatorBase") -> str:
        if isinstance(self, variables.UserDefinedObjectVariable):
            return guarded_type_name(tx, self.python_type(), self.cls_source)
        return "frozendict"

    def tp_richcompare_impl(
        self: "ConstDictVariable | FrozenDictVariable",
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        if op not in ("__eq__", "__ne__") or not isinstance(
            other, (ConstDictVariable, FrozenDictVariable)
        ):
            return ConstantVariable.create(NotImplemented)
        for mapping in (self, other):
            if isinstance(mapping, NNModuleHooksDictVariable):
                mapping.guard_frozen_operand(tx)
            elif isinstance(mapping, ConstDictVariable):
                if isinstance(mapping, DunderDictVariable):
                    # Equality observes the starting keys even if no value is read.
                    ConstDictVariable.install_dict_keys_match_guard(mapping)
                mapping.install_dict_order_guard(tx)
        if len(self.items) != len(other.items):
            return ConstantVariable.create(op == "__ne__")
        # dict_equal_lock_held reads live entries. A callback can replace a
        # later value or clear the table, ending the scan immediately.
        items = self.items
        entries = iter(
            items.items()
            if isinstance(items, SideEffectsProxyDict)
            else dict.items(items)
        )
        while self.items:
            try:
                key, value = next(entries)
            except StopIteration:
                break
            except RuntimeError:
                unimplemented(
                    gb_type="Dictionary keys changed during frozendict comparison",
                    context="dict_equal_lock_held",
                    explanation="Dynamo cannot track the position of the next entry after a comparison changes the dictionary's keys.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            candidate = other.items.get(key)
            if candidate is None or isinstance(candidate, variables.DeletedVariable):
                return ConstantVariable.create(op == "__ne__")
            equal = generic_richcompare_bool(
                tx, value.realize(), candidate.realize(), "__eq__"
            )
            if not specialize_symnode(generic_is_true(tx, equal)).as_python_constant():
                return ConstantVariable.create(op == "__ne__")
        return ConstantVariable.create(op == "__eq__")

    def frozen_copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if pyfrozendict_checkexact(self):
            return self
        storage = ConstDictVariable({}, mutation_type=ValueMutationNew())
        if self.items:
            storage.dict_update(
                tx, [self], {}, container_name="frozendict", is_copy=True
            )
        return FrozenDictVariable.create(storage)

    def frozen_fromkeys(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        cls = None
        if isinstance(self, variables.UserDefinedObjectVariable):
            cls = VariableTracker.build(tx, self.python_type(), self.cls_source)
        builtin = cast(
            variables.FrozenDictBuiltinVariable,
            VariableTracker.build(tx, torch._frozendict),
        )
        return builtin.fromkeys(tx, args, kwargs, cls=cls)

    tp_methods = {
        "__contains__": Method.from_slot(sq_contains_impl),
        "__getitem__": Method.from_slot(mp_subscript_impl),
        "copy": Method(frozen_copy),
        "fromkeys": Method(frozen_fromkeys),
        "get": Method(ConstDictVariable.dict_get),
        "keys": Method(frozen_keys),
        "values": Method(frozen_values),
        "items": Method(frozen_items),
        "__reversed__": Method(frozen_reversed),
    }

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        from .functions import SkipFunctionVariable
        from .hashable import RawHash
        from .object_protocol import generic_hash_impl

        if self.cached_hash is not None:
            return self.cached_hash

        keys_to_check = [key.vt for key in self.items]
        has_user_hash = self._has_user_hash(
            (keys_to_check, list(self.items.values())), check_history=True
        )
        if self.source and has_user_hash:
            unimplemented(
                gb_type="Preexisting frozendict with user-defined hashes",
                context=self.python_type_name(),
                explanation="The builtin may have cached a hash before user-defined keys or values changed. Dynamo cannot inspect that cache.",
                hints=["Construct the frozendict inside the compiled function."],
            )
        # CPython mixes saved key hashes with current value hashes, then caches
        # the successful result. Preserve collisions instead of building a set.
        mask = (1 << sys.hash_info.width) - 1
        acc = 0
        is_fake = False

        seen: set[VariableTracker] = set()

        def guard_identity_hash(item: VariableTracker) -> None:
            nonlocal is_fake
            item = item.realize()
            if item in seen:
                return
            seen.add(item)
            hash_fn = mro_lookup(item.python_type(), "__hash__")
            # Follow hash inputs only, not a method receiver's unrelated contents.
            if hash_fn is tuple.__hash__ and isinstance(item, variables.TupleVariable):
                for child in item.items:
                    guard_identity_hash(child)
            elif hash_fn is frozenset.__hash__ and isinstance(
                item, variables.FrozensetVariable
            ):
                for child in item.items:
                    guard_identity_hash(child.vt)
            elif (
                isinstance(item, FrozenDictVariable)
                and hash_fn is torch._frozendict.__hash__
            ):
                for key, value in item.items.items():
                    guard_identity_hash(key.vt)
                    guard_identity_hash(value)
            elif (
                isinstance(item, SkipFunctionVariable)
                and type(item.value) is types.BuiltinFunctionType
            ):
                # Preserve normal escape restrictions without rehashing user keys.
                is_fake = True

        for item in (*keys_to_check, *self.items.values()):
            guard_identity_hash(item)
        for key, value in self.items.items():
            value_hash, fake = generic_hash_impl(tx, value)
            pair_hash = hash((RawHash(key._hash), RawHash(value_hash))) & mask
            acc ^= ((pair_hash ^ 89869747) ^ (pair_hash << 16)) * 3644798167 & mask
            is_fake |= key._hash_is_identity or fake
        acc ^= (len(self.items) + 1) * 1927868237 & mask
        acc ^= (acc >> 11) ^ (acc >> 25)
        acc = (acc * 69069 + 907133923) & mask
        if acc == mask:
            acc = 590923713
        if acc > sys.maxsize:
            acc -= mask + 1
        self.cached_hash = (acc, is_fake)
        self.reconstruction_unsafe |= has_user_hash
        return self.cached_hash

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
        *,
        allow_identity_shortcut: bool = True,
    ) -> VariableTracker:
        if not pyanydict_check(other):
            return ConstantVariable.create(NotImplemented)
        if not all(
            isinstance(mapping, (ConstDictVariable, FrozenDictVariable))
            for mapping in (self, other)
        ):
            unimplemented(
                gb_type="Unsupported dictionary union storage",
                context=f"{type(self)}, {type(other)}",
                explanation="Dynamo cannot access this dictionary's stored keys and values.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        left, right = (other, self) if reverse else (self, other)
        for mapping in (left, right):
            if isinstance(mapping, NNModuleHooksDictVariable):
                mapping.guard_frozen_operand(tx)
            elif isinstance(mapping, ConstDictVariable):
                mapping.install_dict_order_guard(tx)
        # Only frozendict_or has identity shortcuts; _PyDict_Or always copies.
        if allow_identity_shortcut and pyfrozendict_checkexact(left):
            if not left.items and pyfrozendict_checkexact(right):
                return right
            if not right.items and (
                pyanydict_checkexact(right)
                or (
                    isinstance(right, NNModuleHooksDictVariable)
                    and right.source
                    and type(tx.output.resolve_source_value(right.source)) is dict
                )
            ):
                return left
        storage = VariableTracker.build(tx, {})
        if not isinstance(storage, ConstDictVariable):
            raise AssertionError("expected dictionary storage")
        if left.items:
            storage.dict_update(tx, [left], {}, is_copy=True)
        storage.dict_update(tx, [right], {})
        if pyfrozendict_check(left):
            return FrozenDictVariable.create(storage)
        return storage


class MappingProxyVariable(VariableTracker):  # noqa: RVT001
    # PyDictProxy_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/descrobject.c#L1995
    _cpython_type = types.MappingProxyType

    # proxies to the VariableTracker of the wrapped mapping
    def __init__(self, dv_dict: VariableTracker, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.dv_dict = dv_dict

    def python_type(self) -> type:
        return types.MappingProxyType

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # mappingproxy.__hash__ delegates to the underlying dict, which
        # raises TypeError. Mirror that behavior.
        return self.dv_dict.tp_hash_impl(tx)

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return self.dv_dict.unpack_var_sequence(tx)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # load types.MappingProxyType
        if self.source:
            msg = (
                f"Preexisting MappingProxyVariable (source: {self.source}) cannot be reconstructed "
                "because the connection to the original dict will be lost."
            )
            unimplemented(
                gb_type="mapping proxy cannot be reconstructed",
                context=f"Source: {self.source}",
                explanation=msg,
                hints=[
                    "Use a mapping proxy constructed in the same `torch.compile` region.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(types),
                    codegen.create_load_attr("MappingProxyType"),
                ]
            )
        )
        codegen(self.dv_dict)
        codegen.extend_output(create_call_function(1, False))

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # mappingproxy_getitem: https://github.com/python/cpython/blob/62a6e898e01/Objects/descrobject.c#L1052-L1056
        # TODO(follow-up): add tests for invalid key type, missing key
        return self.dv_dict.mp_subscript_impl(tx, key)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.dv_dict.call_method(tx, name, args, kwargs)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.dv_dict.tp_iter_impl(tx)

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # https://github.com/python/cpython/blob/60403a5409ff/Objects/descrobject.c#L1087-L1095
        return self.dv_dict.sq_contains_impl(tx, item)

    def mp_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.dv_dict.mp_length_impl(tx)

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # mappingproxy_or: unwrap either proxy operand, then PyNumber_Or.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/descrobject.c (mappingproxy_or)
        left, right = (other, self) if reverse else (self, other)
        if isinstance(left, MappingProxyVariable):
            left = left.dv_dict
        if isinstance(right, MappingProxyVariable):
            right = right.dv_dict
        return binary_op(tx, left, right, "nb_or", "|")

    def nb_inplace_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/descrobject.c (mappingproxy_ior)
        msg = f"'|=' is not supported by {self.python_type_name()}; use '|' instead"
        raise_type_error(tx, msg)

    def _check_class_attr_mutation(self, tx: "InstructionTranslatorBase") -> None:
        # The wrapped mapping is built from the real object, so it does not see
        # class attribute writes made earlier in the trace until they replay.
        side_effects = tx.output.side_effects
        for vt in side_effects.store_attr_mutations:
            if not isinstance(vt, variables.UserDefinedClassVariable):
                continue
            if not side_effects.has_pending_mutation(vt):
                continue
            # type's own __dict__ getter, so a metaclass __dict__ is bypassed.
            class_dict = type.__dict__["__dict__"].__get__(vt.value)
            mapping = gc.get_referents(class_dict)[0]
            if mapping in side_effects and side_effects[mapping] is self.dv_dict:
                unimplemented(
                    gb_type="mapping proxy of class with pending attribute mutation",
                    context=f"class: {vt.value}",
                    explanation="The class __dict__ does not reflect class attributes set earlier in the traced code.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        self._check_class_attr_mutation(tx)
        return VariableTracker.build(
            tx, f"mappingproxy({tracked_repr(tx, self.dv_dict)})"
        )

    def tp_str_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        self._check_class_attr_mutation(tx)
        return generic_str(tx, self.dv_dict)

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # mappingproxy_richcompare delegates to the underlying mapping:
        # https://github.com/python/cpython/blob/60403a5409ff/Objects/descrobject.c#L1231-L1236
        from .object_protocol import generic_richcompare

        return generic_richcompare(tx, self.dv_dict, other, op)


class NNModuleHooksDictVariable(ConstDictVariable):
    # Ordinary hook dispatch can reuse the same callbacks across different IDs.
    def guard_frozen_operand(self, tx: "InstructionTranslatorBase") -> None:
        if self.source:
            install_guard(self.source.make_guard(GuardBuilder.TYPE_MATCH))
            ConstDictVariable.install_dict_keys_match_guard(self)
            self.install_dict_order_guard(tx)

    def install_dict_keys_match_guard(
        self, *, recompile_hint: str | None = None
    ) -> None:
        pass

    def install_dict_contains_guard(
        self,
        tx: "InstructionTranslatorBase",
        key: HashableTracker,
        *,
        key_present: bool | None = None,
        recompile_hint: str | None = None,
    ) -> None:
        pass


class NNModuleHooksOrderedDictVariable(NNModuleHooksDictVariable, OrderedDictVariable):
    pass


class BaseDictViewVariable(VariableTracker):
    """Common behavior for the three dict view trackers; models no Python type."""

    kv: str | None = None

    def __init__(
        self, dv_dict: ConstDictVariable | FrozenDictVariable, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        if self.kv not in ("keys", "values", "items"):
            raise AssertionError(
                f"Expected kv to be 'keys', 'values', or 'items', got {self.kv!r}"
            )
        if not isinstance(dv_dict, (ConstDictVariable, FrozenDictVariable)):
            raise AssertionError(f"Expected dictionary tracker, got {type(dv_dict)}")
        self.dv_dict = dv_dict

    @classmethod
    def create(
        cls, dv_dict: ConstDictVariable | FrozenDictVariable
    ) -> "BaseDictViewVariable":
        return cls(dv_dict)

    @property
    def view_items(self) -> Any:
        if self.kv is None:
            raise AssertionError("kv must not be None")
        return getattr(self.dv_dict.items, self.kv)()

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        # Returns an iterable of the unpacked items
        # Implement in the subclasses
        raise NotImplementedError

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return self.view_items_vt

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.kv is None:
            raise AssertionError("kv must not be None for reconstruct")
        if isinstance(self.dv_dict, variables.UserDefinedFrozenDictVariable):
            codegen.load_import_from("builtins", "frozendict")
            codegen.load_method(self.kv)
            codegen(self.dv_dict)
            codegen.call_method(1)
        else:
            codegen(self.dv_dict)
            codegen.load_method(self.kv)
            codegen.call_method(0)

    # dictview_mapping getset returns a read-only mappingproxy of the underlying
    # dict. https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L5032-L5040
    tp_getset = {
        "mapping": GetSet(
            lambda s, _: MappingProxyVariable(s.dv_dict), readonly_setter
        ),
    }

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/v3.13.3/Objects/dictobject.c#L5741-L5765
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "...")
            if self.kv == "keys":
                items = ", ".join(tracked_repr(tx, key.vt) for key in self.view_items)
            elif self.kv == "values":
                items = ", ".join(tracked_repr(tx, value) for value in self.view_items)
            else:  # items
                items = ", ".join(
                    f"({tracked_repr(tx, key.vt)}, {tracked_repr(tx, value)})"
                    for key, value in self.view_items
                )
        return VariableTracker.build(tx, f"{self.python_type_name()}([{items}])")

    def dict_view_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # dict_keys/values/items __reversed__: reverse insertion order.
        # Not a C-level slot, so it lives in tp_methods rather than call_method.
        if isinstance(self.dv_dict, FrozenDictVariable) or (
            isinstance(self, DictItemsVariable)
            and isinstance(self.dv_dict, OrderedDictVariable)
        ):
            from .iter import ReconstructibleDictIterator

            return ReconstructibleDictIterator.from_view(self, reverse=True)
        if self.dv_dict.source and not is_constant_source(self.dv_dict.source):
            tx.output.guard_on_key_order.add(self.dv_dict.source)
        return variables.ListIteratorVariable(
            list(reversed(self.view_items_vt)),
            mutation_type=ValueMutationNew(),
        )

    def isdisjoint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import SourcelessBuilder

        return SourcelessBuilder.create(
            tx, polyfills.dictview_isdisjoint
        ).call_function(tx, [self, *args], kwargs)

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/dictobject.c#L6992-L6998
    tp_methods = {
        "__reversed__": Method(dict_view_reversed),
    }

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """Sequence length for dict view objects."""
        return VariableTracker.build(tx, len(self.view_items))


def _dictview_set_is_hashable(self: BaseDictViewVariable) -> bool:
    return False


def _dictview_set_hash_impl(
    self: BaseDictViewVariable, tx: "InstructionTranslatorBase"
) -> tuple[int, bool]:
    raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")


def _dictviews_or(
    self: BaseDictViewVariable,
    tx: "InstructionTranslatorBase",
    other: VariableTracker,
    reverse: bool = False,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6142-L6155 (dictviews_or)
    s = VariableTracker.build(tx, set).call_function(tx, [self], {})
    s.call_method(tx, "update", [other], {})
    return s


def _dictviews_sub(
    self: BaseDictViewVariable,
    tx: "InstructionTranslatorBase",
    other: VariableTracker,
    reverse: bool = False,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6036 (dictviews_sub)
    self_, other_ = (other, self) if reverse else (self, other)
    s = VariableTracker.build(tx, set).call_function(tx, [self_], {})
    s.call_method(tx, "difference_update", [other_], {})
    return s


def _dictview_intersect(
    self: BaseDictViewVariable,
    tx: "InstructionTranslatorBase",
    other: VariableTracker,
    reverse: bool = False,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/3.13/Objects/dictobject.c#L6105-L6188 (_PyDictView_Intersect)
    s = VariableTracker.build(tx, set).call_function(tx, [self], {})
    s.call_method(tx, "intersection_update", [other], {})
    return s


def _dictviews_xor(
    self: BaseDictViewVariable,
    tx: "InstructionTranslatorBase",
    other: VariableTracker,
    reverse: bool = False,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/3.13/Objects/dictobject.c#L6305-L6325 (dictviews_xor)
    s = VariableTracker.build(tx, set).call_function(tx, [self], {})
    s.call_method(tx, "symmetric_difference_update", [other], {})
    return s


class DictKeysVariable(BaseDictViewVariable):
    # PyDictKeys_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6365
    _cpython_type = dict_keys

    kv = "keys"

    is_hashable = _dictview_set_is_hashable
    tp_hash_impl = _dictview_set_hash_impl
    nb_or_impl = _dictviews_or
    nb_subtract_impl = _dictviews_sub
    nb_and_impl = _dictview_intersect
    nb_xor_impl = _dictviews_xor

    @property
    def set_items(self) -> set[VariableTracker]:
        return set(self.view_items)

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        # Returns an iterable of the unpacked items
        return [x.vt for x in self.view_items]

    def python_type(self) -> type:
        return dict_keys

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import DictKeysIterator, ReconstructibleDictIterator

        if isinstance(self.dv_dict, FrozenDictVariable):
            return ReconstructibleDictIterator.from_view(self)
        if self.dv_dict.source and not is_constant_source(self.dv_dict.source):
            tx.output.guard_on_key_order.add(self.dv_dict.source)
        return DictKeysIterator.create(self.dv_dict.items)

    def debug_repr(self) -> str:
        if not self.view_items:
            return "dict_keys([])"
        else:
            items: list[str] = []
            for k in self.view_items:
                key_str = _item_debug_repr(k.vt)
                items.append(key_str)
            return "dict_keys([" + ", ".join(items) + "])"

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # dictkeys_contains hands dv_dict to PyDict_Contains, a struct lookup,
        # so a dict subclass's __contains__ never runs -- call the base slot
        # rather than dispatching on dv_dict's type.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L5998-L6005
        return ConstDictVariable.sq_contains_impl(self.dv_dict, tx, item)

    tp_methods = {
        "isdisjoint": Method(BaseDictViewVariable.isdisjoint),
    }

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # dictview_richcompare: accepts set/frozenset and dict_keys/dict_items.
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L5952-L6010
        # Uses a polyfill with len() and ``in`` so that Dynamo traces through
        # sq_length/sq_contains, matching CPython's use of PyObject_Size and
        # PySequence_Contains.
        from .builder import SourcelessBuilder

        if not _is_set_or_dictview(other):
            return ConstantVariable.create(NotImplemented)
        return SourcelessBuilder.create(
            tx, polyfills.dictview_richcompare
        ).call_function(
            tx,
            [
                SourcelessBuilder.create(tx, cmp_name_to_op_mapping[op]),
                self,
                other,
            ],
            {},
        )


class DictValuesVariable(BaseDictViewVariable):
    # PyDictValues_Type: https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L6615
    _cpython_type = dict_values

    kv = "values"

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        return list(self.view_items)

    def python_type(self) -> type:
        return dict_values

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import DictValuesIterator, ReconstructibleDictIterator

        if isinstance(self.dv_dict, FrozenDictVariable):
            return ReconstructibleDictIterator.from_view(self)
        if self.dv_dict.source and not is_constant_source(self.dv_dict.source):
            tx.output.guard_on_key_order.add(self.dv_dict.source)
        return DictValuesIterator.create(self.dv_dict.items)

    def debug_repr(self) -> str:
        if not self.view_items:
            return "dict_values([])"
        else:
            items: list[str] = []
            for v in self.view_items:
                val_str = _item_debug_repr(v)
                items.append(val_str)
            return "dict_values([" + ", ".join(items) + "])"


class DictItemsVariable(BaseDictViewVariable):
    # PyDictItems_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6477
    _cpython_type = dict_items

    kv = "items"

    storage_order: bool = False

    @classmethod
    def create(
        cls,
        dv_dict: ConstDictVariable | FrozenDictVariable,
        *,
        storage_order: bool = False,
    ) -> "DictItemsVariable":
        view = cls(dv_dict)
        view.storage_order = storage_order
        return view

    @property
    def view_items(self) -> Any:
        if self.storage_order:
            return dict.items(self.dv_dict.items)
        return super().view_items

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.storage_order:
            codegen.load_import_from("builtins", "dict")
            codegen.load_method("items")
            codegen(self.dv_dict)
            codegen.call_method(1)
        else:
            super().reconstruct(codegen)

    is_hashable = _dictview_set_is_hashable
    tp_hash_impl = _dictview_set_hash_impl
    nb_or_impl = _dictviews_or
    nb_subtract_impl = _dictviews_sub
    nb_and_impl = _dictview_intersect
    nb_xor_impl = _dictviews_xor

    @property
    def set_items(self) -> set["HashableTracker"]:
        return {
            HashableTracker(variables.TupleVariable([k.vt, v]))
            for k, v in self.view_items
        }

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        # Returns an iterable of the unpacked items
        return [variables.TupleVariable([k.vt, v]) for k, v in self.view_items]

    def python_type(self) -> type:
        if isinstance(self.dv_dict, OrderedDictVariable):
            return type(self.view_items)
        return dict_items

    def debug_repr(self) -> str:
        if not self.view_items:
            return "dict_items([])"
        else:
            items: list[str] = []
            for k, v in self.view_items:
                key_str = _item_debug_repr(k.vt)
                val_str = _item_debug_repr(v)
                items.append(f"({key_str}, {val_str})")
            return "dict_items([" + ", ".join(items) + "])"

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # CPython's dictitems_contains rejects non-pairs before hashing the key.
        if not isinstance(item, variables.TupleVariable) or len(item.items) != 2:
            return ConstantVariable.create(False)
        key, val = item.items
        key_ht = self.dv_dict._lookup_key(
            tx,
            key,
            site_orig=(
                f"({key.source.name if key.source else 'key'}, value) in "
                f"{self.dv_dict.source.name if self.dv_dict.source else 'dict'}.items()"
            ),
        )
        stored = self.dv_dict.items.get(key_ht)
        present = stored is not None and type(stored) is not variables.DeletedVariable
        if isinstance(self.dv_dict, ConstDictVariable):
            self.dv_dict.install_dict_contains_guard(tx, key_ht, key_present=present)
        if not present:
            return ConstantVariable.create(False)
        return generic_richcompare_bool(tx, stored, val, "__eq__")

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # dictview_richcompare: accepts set/frozenset and dict_keys/dict_items.
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L5952-L6010
        # Uses a polyfill with len() and ``in`` so that Dynamo traces through
        # sq_length/sq_contains, matching CPython's use of PyObject_Size and
        # PySequence_Contains.
        from .builder import SourcelessBuilder

        if not _is_set_or_dictview(other):
            return ConstantVariable.create(NotImplemented)
        return SourcelessBuilder.create(
            tx, polyfills.dictview_richcompare
        ).call_function(
            tx,
            [
                SourcelessBuilder.create(tx, cmp_name_to_op_mapping[op]),
                self,
                other,
            ],
            {},
        )

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import DictItemsIterator, ReconstructibleDictIterator

        if isinstance(self.dv_dict, FrozenDictVariable):
            return ReconstructibleDictIterator.from_view(self)
        if self.dv_dict.source and not is_constant_source(self.dv_dict.source):
            tx.output.guard_on_key_order.add(self.dv_dict.source)
        if not self.storage_order and isinstance(self.dv_dict, OrderedDictVariable):
            from .iter import OrderedDictItemsIterator

            return OrderedDictItemsIterator.create(self.dv_dict.items)
        return DictItemsIterator.create(self.dv_dict.items)

    tp_methods = {
        "isdisjoint": Method(BaseDictViewVariable.isdisjoint),
    }


kV = HashableTracker | str


class SideEffectsProxyDict(collections.abc.MutableMapping[kV, VariableTracker]):
    """
    A proxy dict that allows us to track mutations to the dict using side
    effects table as storage.
    """

    @staticmethod
    def get_example_value_dict(vt: VariableTracker) -> dict[str, object]:
        if istype(vt, variables.NestedUserFunctionVariable):
            # NestedUserFunctionVariable is created with MAKE_FUNCTION and its
            # __dict__ starts empty. Any mutation will actually be recorded in
            # the side effects table.
            return {}
        elif isinstance(vt, variables.LocalGeneratorFunctionVariable):
            return SideEffectsProxyDict.get_example_value_dict(vt.vt)
        elif isinstance(vt, variables.UserMethodVariable):
            # method_getattro forwards __dict__ to __func__; a bound method has
            # no __dict__ of its own. Read-only: CPython rejects writes through
            # a method ("'method' object has no attribute 'x'"), and Dynamo
            # matches that because UserMethodVariable does not override
            # get_value_for_setattr, so the VT default declines the store
            # rather than mutating the function's shared __dict__.
            return object.__getattribute__(vt.get_function(), "__dict__")
        elif istype(vt, variables.ExceptionVariable):
            # Synthetic exceptions created during tracing have no backing
            # Python object; their __dict__ starts empty and any custom
            # attribute is recorded in the side effects table.
            return {}
        else:
            value = vt.get_real_python_backed_value()
            if value is not NO_SUCH_SUBOBJ:
                if isinstance(vt, variables.UserDefinedObjectVariable):
                    return vt._getattr_static("__dict__")  # type: ignore[bad-return]
                else:
                    return object.__getattribute__(value, "__dict__")
            else:
                unimplemented(
                    gb_type="unsupported variable type for __dict__ access",
                    context=f"VariableTracker type: {type(vt)}",
                    explanation=f"Dynamo does not know how to get __dict__ from {type(vt)}",
                    hints=[
                        *graph_break_hints.DYNAMO_BUG,
                    ],
                )

    @staticmethod
    def get_value___dict__(
        tx: "InstructionTranslatorBase", vt: VariableTracker
    ) -> dict[str, VariableTracker]:
        # GENERIC_SETATTR on "__dict__" means the whole instance dict was
        # replaced through the __dict__ getset descriptor (obj.__dict__ = ...).
        # Per-key obj.__dict__[name] mutations are tracked as INSTANCE_DICT.
        if isinstance(
            vt, variables.UserDefinedObjectVariable
        ) and tx.output.side_effects.has_pending_mutation_of_attr(
            vt, "__dict__", AttrMutationKind.GENERIC_SETATTR
        ):
            dict_vt = tx.output.side_effects.load_attr(vt, "__dict__")
            if isinstance(dict_vt, ConstDictVariable):
                result = {}
                for key, value in dict_vt.items.items():
                    try:
                        key_value = key.vt.as_python_constant()
                    except NotImplementedError:
                        unimplemented(
                            gb_type="non-constant key in object __dict__",
                            context=f"key={key.vt}",
                            explanation="Dynamo expects object __dict__ replacement keys to be constants.",
                            hints=[*graph_break_hints.SUPPORTABLE],
                        )
                    if not isinstance(key_value, str):
                        unimplemented(
                            gb_type="non-string key in object __dict__",
                            context=f"key={key_value!r}",
                            explanation="Dynamo expects object __dict__ keys to be strings.",
                            hints=[*graph_break_hints.USER_ERROR],
                        )
                    result[key_value] = value
                return result
            # Other replacement forms are not materialized here yet. Leave
            # them on the normal example-value path until Dynamo models their
            # contents explicitly.

        example_value_dict = SideEffectsProxyDict.get_example_value_dict(vt)
        dict_source = vt.source and AttrSource(vt.source, "__dict__")
        if vt.source and issubclass(vt.python_type(), type):
            # A class __dict__ is a mappingproxy; guard its items through tp_dict.
            dict_source = TypeDictSource(vt.source)

        for key in example_value_dict:
            # DictGetItemSource and ConstantVariable model instance dict keys as
            # literals, which excludes the str subclasses PyUnicode_Check allows.
            if not variables.ConstantVariable.is_literal(key):
                unimplemented(
                    gb_type="non-literal key in object __dict__",
                    context=f"key={key!r}, type={type(key)}",
                    explanation="Dynamo models object __dict__ keys as literal constants.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )

        return {
            key: VariableTracker.build(
                tx,
                value,
                source=dict_source and DictGetItemSource(dict_source, key),
            )
            for key, value in example_value_dict.items()
        }

    def __init__(self, item: VariableTracker, tx: "InstructionTranslatorBase") -> None:
        self.item = item
        self.output_graph_weakref = weakref.ref(tx.output)
        self.item_dict = self.get_value___dict__(tx, item)

    @property
    def side_effects(self) -> "SideEffects":
        """
        Resolved per access, not captured in __init__: speculate_subgraph
        replaces the table after tracing a HOP body, so a captured one would
        be stale and its mutations never replayed. It would also form a cycle
        (the table owns this proxy via store_attr_mutations) that keeps
        keepalive tensors alive until a full GC.
        """
        output_graph = self.output_graph_weakref()
        if output_graph is None:
            raise AssertionError("output_graph weakref is dead")
        return output_graph.side_effects

    def _maybe_unwrap_key(self, key: kV) -> str:
        Hasher = HashableTracker
        return key.vt.as_python_constant() if istype(key, Hasher) else key

    def side_effects_table(self) -> dict[str, VariableTracker]:
        return {
            name: value
            for name, value in self.side_effects.store_attr_mutations.get(
                self.item, {}
            ).items()
            if self.side_effects.has_pending_mutation_of_attr(
                self.item, name, AttrMutationKind.INSTANCE_DICT
            )
        }

    def __getitem__(self, key: kV) -> VariableTracker:
        name = self._maybe_unwrap_key(key)
        if self.side_effects.has_pending_mutation_of_attr(
            self.item, name, AttrMutationKind.INSTANCE_DICT
        ):
            return self.side_effects.load_attr(self.item, name, deleted_ok=True)
        return self.item_dict[name]

    def __setitem__(self, key: kV, value: VariableTracker) -> None:
        # Find a way to not hash the key using HashableTracker. CPython's
        # instance __dict__ accepts arbitrary hashable keys when set via the
        # mapping API (only attribute access via setattr requires str), and
        # instance-dict mutations replay with object_setattr_ignore_descriptor
        # (a plain __dict__ store), so a non-str constant key is fine.
        name = self._maybe_unwrap_key(key)
        self.side_effects.store_instance_dict_attr(self.item, name, value)

    def __delitem__(self, key: kV) -> None:
        name = self._maybe_unwrap_key(key)
        self.side_effects.store_instance_dict_attr(
            self.item, name, variables.DeletedVariable()
        )

    def __contains__(self, key: kV) -> bool:  # type: ignore[bad-override]
        name = self._maybe_unwrap_key(key)
        if self.side_effects.has_pending_mutation_of_attr(
            self.item, name, AttrMutationKind.INSTANCE_DICT
        ):
            value = self.side_effects.load_attr(self.item, name, deleted_ok=True)
            return not isinstance(value, variables.DeletedVariable)
        return name in self.item_dict

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __iter__(self) -> Iterator[HashableTracker]:
        Hasher = HashableTracker
        d = self.side_effects_table()
        # Replacements retain their positions. Only newly added fields go last.
        for k in self.item_dict:
            if not isinstance(d.get(k), variables.DeletedVariable):
                yield Hasher(ConstantVariable.create(k))
        for k, v in d.items():
            if k not in self.item_dict and not isinstance(v, variables.DeletedVariable):
                yield Hasher(ConstantVariable.create(k))


class DunderDictVariable(ConstDictVariable):
    """represents object.__dict__"""

    # Overrides ConstDictVariable.items: this class backs its storage with
    # the side-effects table (via SideEffectsProxyDict) instead of a real
    # dict, so self.items has a different runtime shape here.
    items: SideEffectsProxyDict  # pyrefly: ignore[bad-override]

    @classmethod
    def create(
        cls,
        tx: "InstructionTranslatorBase",
        vt: VariableTracker,
    ) -> "DunderDictVariable":
        mutation = AttributeMutationExisting() if vt.source else AttributeMutationNew()
        source = vt.source and AttrSource(vt.source, "__dict__")

        return cls(
            vt,
            tx=tx,
            mutation_type=mutation,
            source=source,
        )

    def __init__(
        self,
        vt: VariableTracker,
        tx: "InstructionTranslatorBase",
        **kwargs: Any,
    ) -> None:
        super().__init__({}, **kwargs)
        self.items = SideEffectsProxyDict(vt, tx)

    def setitem(self, name: str, value: VariableTracker) -> None:
        self.items[name] = value

    def delitem(self, name: str) -> None:
        if not self.contains(name):
            raise KeyError(name)
        del self.items[name]

    def getitem(self, name: str) -> VariableTracker:
        return self.items[name]

    def contains(self, name: str) -> bool:
        return name in self.items

    def getitem_or_default(
        self,
        name: str,
        default: Callable[[], VariableTracker],
    ) -> VariableTracker:
        if self.contains(name):
            return self.getitem(name)
        else:
            value = default()
            self.items[name] = value
            return value

    def dict_copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "ConstDictVariable":
        # self.items is a SideEffectsProxyDict keyed by HashableTracker, which
        # is not a VariableTracker; dict()'s overloads (constrained here to
        # ConstDictVariable.__init__'s VariableTracker key type) have no shape
        # for a HashableTracker-keyed mapping, even though __init__ accepts it.
        return ConstDictVariable(
            # pyrefly: ignore[no-matching-overload]
            dict(self.items),
            mutation_type=ValueMutationNew(),
            source=None,
        )

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/dictobject.c#L5252-L5273
    tp_methods = {
        "copy": Method(dict_copy),
    }

    # Mutations to __dict__ are tracked through side effects (SideEffectsProxyDict),
    # so we don't need to install guards. Guard installation is overridden to no-op.
    def install_dict_keys_match_guard(
        self, *, recompile_hint: str | None = None
    ) -> None:
        pass

    def install_dict_contains_guard(
        self,
        tx: "InstructionTranslatorBase",
        key: HashableTracker,
        *,
        key_present: bool | None = None,
        recompile_hint: str | None = None,
    ) -> None:
        pass
