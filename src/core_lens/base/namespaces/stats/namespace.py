"""The ``result.stats`` namespace, assembled from one mixin per method family."""

from __future__ import annotations

from core_lens.base.namespaces.stats.anomaly import AnomalyMixin
from core_lens.base.namespaces.stats.change import ChangeMixin
from core_lens.base.namespaces.stats.correlate import CorrelateMixin
from core_lens.base.namespaces.stats.describe import DescribeMixin
from core_lens.base.namespaces.stats.hypothesis import TestMixin
from core_lens.base.namespaces.stats.similarity import SimilarityMixin


class StatsNamespace(
    DescribeMixin,
    CorrelateMixin,
    TestMixin,
    ChangeMixin,
    AnomalyMixin,
    SimilarityMixin,
):
    """Statistical methods on ``result.stats.*``.

    All methods return a fresh :class:`~core_lens.base.result.Result`.
    Computed values always go in ``data``; method parameters go in ``metadata``.
    """
