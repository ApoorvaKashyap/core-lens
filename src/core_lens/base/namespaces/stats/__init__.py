"""Statistical analysis namespace for core_lens Result objects.

One module per method family; :class:`StatsNamespace` combines them.
"""

from core_lens.base.namespaces.stats._common import _sf
from core_lens.base.namespaces.stats.enums import (
    AnomalyCrossMethod,
    AnomalyTsMethod,
    ChangeMethod,
    CorrelateMethod,
    CorrelationError,
    SimilarityMethod,
    TestMethod,
)
from core_lens.base.namespaces.stats.namespace import StatsNamespace

__all__ = [
    "AnomalyCrossMethod",
    "AnomalyTsMethod",
    "ChangeMethod",
    "CorrelateMethod",
    "CorrelationError",
    "SimilarityMethod",
    "StatsNamespace",
    "TestMethod",
    "_sf",
]
