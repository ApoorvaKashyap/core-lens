"""Core Lens package."""

try:
    from ._version import __version__
except ImportError:
    __version__ = "0.1.0"

from core_lens.aoi import AoI, SeasonConfig
from core_lens.cache import cache_info, clear_cache, configure_cache
from core_lens.entities.tehsil import TehsilEntity
from core_lens.errors import NotMaterialisedError, UnknownColumnError
from core_lens.places import PlaceMatch, PlaceNotFoundError

from loguru import logger

logger.disable("core_lens")

__all__ = [
    "__version__",
    "AoI",
    "NotMaterialisedError",
    "PlaceMatch",
    "PlaceNotFoundError",
    "SeasonConfig",
    "TehsilEntity",
    "cache_info",
    "clear_cache",
    "configure_cache",
    "UnknownColumnError",
]
