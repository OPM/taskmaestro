"""Isolate plain configuration data without copying opaque runtime objects."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import BaseModel


def copy_config[T](value: T) -> T:
    """Copy built-in containers and models; share any other objects by identity."""
    memo: dict[int, Any] = {}
    seen: set[int] = set()

    def preserve_opaque(item: Any) -> None:
        identity = id(item)
        if identity in seen:
            return
        seen.add(identity)

        if type(item) is dict:
            for key, child in item.items():
                preserve_opaque(key)
                preserve_opaque(child)
        elif type(item) in (list, tuple, set, frozenset):
            for child in item:
                preserve_opaque(child)
        elif isinstance(item, BaseModel):
            preserve_opaque(item.__dict__)
            preserve_opaque(item.__pydantic_extra__)
            preserve_opaque(getattr(item, "__pydantic_private__", None))
        elif type(item) is not bytearray:
            # Includes immutable scalars and objects intentionally shared with tasks.
            memo[identity] = item

    preserve_opaque(value)
    return deepcopy(value, memo)
