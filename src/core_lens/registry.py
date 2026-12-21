"""Process-wide registry of entity classes, filled by ``AoI.register``.

It lives in its own module so that the base layer (entities, views) can look
entities up without importing :mod:`core_lens.aoi`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core_lens.base.entity import BaseEntity

__all__ = ["_REGISTRY"]

#: Entity name -> entity class. Registration is explicit; there is no
#: auto-discovery.
_REGISTRY: dict[str, type[BaseEntity]] = {}
