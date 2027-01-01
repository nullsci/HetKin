"""Leak-safe, GC-aware bounded identity caches for compiled JAX kernels.

Replaces fragile raw ``id(obj)`` cache keys that risk either silent stale hits
after garbage collection reuses memory addresses or unbounded memory leaks when
caches hold strong references to short-lived targets.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import itertools
import threading
from typing import Any, Generic, TypeVar
import weakref

_V = TypeVar("_V")

_UID_COUNTER = itertools.count(1)
_UID_LOCK = threading.RLock()
# Maps raw id(obj) -> (weakref_to_obj, unique_monotonic_uid) ONLY while obj is live.
_LIVE_OBJECT_UIDS: dict[int, tuple[weakref.ref[Any], int]] = {}


def _release_object_uid(raw_id: int, expected_uid: int) -> None:
    with _UID_LOCK:
        entry = _LIVE_OBJECT_UIDS.get(raw_id)
        if entry is not None and entry[1] == expected_uid:
            _LIVE_OBJECT_UIDS.pop(raw_id, None)


def _get_or_create_weak_uid(obj: Any) -> tuple[weakref.ref[Any], int] | None:
    """Return ``(weakref, monotonic_uid)`` if ``obj`` supports weak references."""
    raw_id = id(obj)
    with _UID_LOCK:
        existing = _LIVE_OBJECT_UIDS.get(raw_id)
        if existing is not None and existing[0]() is obj:
            return existing
    uid = next(_UID_COUNTER)

    def _on_uid_gc(_ref: weakref.ref[Any]) -> None:
        _release_object_uid(raw_id, uid)

    try:
        ref = weakref.ref(obj, _on_uid_gc)
    except TypeError:
        return None
    with _UID_LOCK:
        existing = _LIVE_OBJECT_UIDS.get(raw_id)
        if existing is not None and existing[0]() is obj:
            return existing
        _LIVE_OBJECT_UIDS[raw_id] = (ref, uid)
        return ref, uid


class _WeakIdentityToken:
    """Hashable cache-key element bound to one weakref-tracked object lifetime."""

    __slots__ = ("_ref", "_uid")

    def __init__(self, ref: weakref.ref[Any], uid: int) -> None:
        self._ref = ref
        self._uid = uid

    @property
    def obj(self) -> Any:
        return self._ref()

    def __hash__(self) -> int:
        return self._uid

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _WeakIdentityToken):
            return False
        if self._uid != other._uid:
            return False
        live = self._ref()
        return live is not None and live is other._ref()


@dataclass(frozen=True, slots=True)
class _StrongIdentityToken:
    """Fallback identity token for non-weakrefable objects in bounded LRU caches."""

    target: Any

    def __hash__(self) -> int:
        return object.__hash__(self.target)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _StrongIdentityToken) and self.target is other.target


def identity_token(obj: Any) -> Any:
    """Return a GC-safe cache-key token for an arbitrary Python object.

    Weakrefable objects produce a monotonic lifetime-unique token that never
    collides across garbage-collection address reuse. Non-weakrefable objects
    fall back to an identity-comparing wrapper (intended only inside bounded LRU
    caches).
    """
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    weak_pair = _get_or_create_weak_uid(obj)
    if weak_pair is not None:
        return _WeakIdentityToken(weak_pair[0], weak_pair[1])
    return _StrongIdentityToken(obj)


def weak_object_accessor(obj: Any) -> Callable[[], Any]:
    """Return a zero-arg accessor holding only a weak reference when possible.

    Closures inside JIT-compiled callables use this so module-level caches do not
    form uncollectable strong-reference cycles back to cached models or hooks.
    """
    try:
        ref = weakref.ref(obj)
    except TypeError:
        return lambda: obj

    obj_type = type(obj).__name__

    def _get() -> Any:
        live = ref()
        if live is None:
            raise ReferenceError(f"cached {obj_type} instance was garbage-collected")
        return live

    return _get


class BoundedIdentityCache(Generic[_V]):
    """Bounded LRU cache that automatically evicts entries when tracked objects die."""

    def __init__(self, maxsize: int = 128) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self._maxsize = int(maxsize)
        self._entries: OrderedDict[Any, _V] = OrderedDict()
        # Keep weakrefs + callback handles alive per key so GC triggers eviction.
        self._eviction_hooks: dict[Any, list[weakref.ref[Any]]] = {}
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _evict_key(self, key: Any) -> None:
        with self._lock:
            self._entries.pop(key, None)
            self._eviction_hooks.pop(key, None)

    def get(self, key: Any, default: _V | None = None) -> _V | None:
        with self._lock:
            if key not in self._entries:
                return default
            self._entries.move_to_end(key)
            return self._entries[key]

    def set(self, key: Any, value: _V, *, tracked_objects: tuple[Any, ...] = ()) -> None:
        cache_ref = weakref.ref(self)
        hooks: list[weakref.ref[Any]] = []
        for obj in tracked_objects:
            if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
                continue

            def _on_obj_gc(_ref: weakref.ref[Any], k: Any = key) -> None:
                c = cache_ref()
                if c is not None:
                    c._evict_key(k)

            try:
                hooks.append(weakref.ref(obj, _on_obj_gc))
            except TypeError:
                continue

        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            if hooks:
                self._eviction_hooks[key] = hooks
            while len(self._entries) > self._maxsize:
                oldest_key, _ = self._entries.popitem(last=False)
                self._eviction_hooks.pop(oldest_key, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._eviction_hooks.clear()


__all__ = ["BoundedIdentityCache", "identity_token", "weak_object_accessor"]
