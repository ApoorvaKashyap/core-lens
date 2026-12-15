"""Hypothesis tests: ``result.stats.test``."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl

from core_lens.base.namespaces.stats._common import _StatsBase, _coerce_method, _sf
from core_lens.base.namespaces.stats.enums import (
    TestMethod,
)
from core_lens.utils.optional import requires

if TYPE_CHECKING:
    from core_lens.base.result import Result


class TestMixin(_StatsBase):
    """Group, period and one-sample tests."""

    def test(
        self,
        column: str | pl.Expr,
        groups: str | None = None,
        periods: list[tuple[int, int]] | None = None,
        against: float | None = None,
        method: TestMethod | None = None,
        significance_level: float = 0.05,
    ) -> Result:
        """Hypothesis test in three modes: group-based, period-based, single-sample.

        Args:
            column (str | pl.Expr): Numeric column, or a named Polars expression, to test.
            groups (str | None, optional): Categorical column to split groups on.
            periods (list[tuple[int, int]] | None, optional): List of inclusive ``(from_year, to_year)``
                period tuples, matched against the integer ``year`` column. Works on annual and
                sub-annual results; on sub-annual data every row in the period is a sample.
            against (float | None, optional): Reference value for a one-sample test.
            method (TestMethod | None, optional): A :class:`~core_lens.base.namespaces.stats.TestMethod` enum value.
                If ``None``, chosen by a Shapiro-Wilk normality check on each sample
                separately: ``T_TEST`` when all are normal, otherwise ``WILCOXON`` for
                ``against`` and ``MANN_WHITNEY`` for two groups / periods. More than
                two groups or periods always use ``KRUSKAL``; an explicit two-sample
                method is replaced with a warning. ``metadata["method"]`` names the
                test that ran and ``metadata["method_auto_selected"]`` says whether it
                was chosen automatically.
            significance_level (float, optional): Alpha level for ``significant`` flag (default 0.05).

        Returns:
            Result: Result whose data has per-group descriptive stats
            ``group | n | mean | std | median`` and
            ``metadata`` with ``statistic``, ``p_value``, ``significant``.

        Raises:
            ValueError: If none of ``groups``, ``periods``, ``against`` supplied,
                if ``method`` is not recognised, or if fewer than two groups or
                periods are given.

        Under the hood:
            Uses ``scipy.stats`` functions for statistical testing.
            - ``shapiro`` is used for normality testing to auto-select parametric vs non-parametric methods.
            - Parametric tests: ``ttest_1samp``, ``ttest_ind``.
            - Non-parametric tests: ``wilcoxon``, ``mannwhitneyu``, ``ks_2samp``, ``kruskal``.

        """
        ns, (column,), exprs = self._with_exprs([column])
        if exprs:
            out = ns.test(
                column,
                groups=groups,
                periods=periods,
                against=against,
                method=method,
                significance_level=significance_level,
            )
            return self._record_exprs(out, exprs)
        self._check_columns([column, groups], "test")
        with requires("stats"):
            import scipy.stats as sp

        method = _coerce_method(method, TestMethod)
        if method is not None and not isinstance(method, TestMethod):
            raise ValueError(
                f"StatsNamespace.test: method must be a TestMethod. Valid options: {[e.name for e in TestMethod]}."
            )

        df = self._collect(
            column, groups, self._year_col() if periods is not None else None
        )

        def values(frame: pl.DataFrame) -> np.ndarray:
            return frame[column].drop_nulls().to_numpy().astype(float)

        mode_meta: dict[str, Any]
        if against is not None:
            labels, samples = ["all"], [values(df)]
            mode_meta = {"against": against}
        elif groups is not None:
            group_names = df[groups].unique().sort().to_list()
            labels = [str(g) for g in group_names]
            samples = [values(df.filter(pl.col(groups) == g)) for g in group_names]
            mode_meta = {"groups": groups}
        elif periods is not None:
            year_col = self._year_col()
            if year_col is None:
                raise ValueError(
                    "StatsNamespace.test: periods mode requires an integer 'year' column, available on "
                    "annual and sub-annual results but not on static results."
                )
            labels = [f"{p[0]}-{p[1]}" for p in periods]
            samples = [
                values(
                    df.filter((pl.col(year_col) >= p[0]) & (pl.col(year_col) <= p[1]))
                )
                for p in periods
            ]
            mode_meta = {"periods": [list(p) for p in periods]}
        else:
            raise ValueError(
                "StatsNamespace.test: Missing test mode. Provide exactly one of: 'groups', 'periods', or 'against'."
            )

        auto_selected = method is None
        if method is None:
            method = _auto_test_method(samples, one_sample=against is not None, sp=sp)

        if against is not None:
            sample = samples[0]
            if method is TestMethod.T_TEST:
                stat, pval = sp.ttest_1samp(sample, against)
            elif method is TestMethod.WILCOXON:
                stat, pval = sp.wilcoxon(sample - against)
            else:
                raise ValueError(
                    f"StatsNamespace.test: method={method!r} is not valid for single-sample test against a reference value. "
                    "Valid options: 't-test', 'wilcoxon'."
                )
            stat_res, pval_res = float(cast(float, stat)), float(cast(float, pval))
        else:
            if len(samples) < 2:
                raise ValueError(
                    f"StatsNamespace.test: comparing groups needs at least two; got {labels}."
                )
            if len(samples) > 2 and method is not TestMethod.KRUSKAL:
                if not auto_selected:
                    warnings.warn(
                        f"StatsNamespace.test: method={method.name} compares two samples; "
                        f"{len(samples)} were given, so Kruskal-Wallis is used instead.",
                        UserWarning,
                        stacklevel=2,
                    )
                method = TestMethod.KRUSKAL
            stat_res, pval_res = _run_test(method, samples, sp)

        data = pl.DataFrame(
            [
                {
                    "group": label,
                    "n": len(a),
                    "mean": _sf(pl.Series(a).mean()) if len(a) else float("nan"),
                    "std": _sf(pl.Series(a).std(ddof=1))
                    if len(a) > 1
                    else float("nan"),
                    "median": _sf(pl.Series(a).median()) if len(a) else float("nan"),
                }
                for label, a in zip(labels, samples)
            ]
        )
        metadata: dict[str, Any] = {
            "method": method.value,
            "statistic": stat_res,
            "p_value": pval_res,
            "significant": bool(pval_res < significance_level),
            "significance_level": significance_level,
            **mode_meta,
        }
        metadata["method_auto_selected"] = auto_selected
        return self._r._replace(data=data, has_geometry=False, metadata=metadata)


def _auto_test_method(
    samples: list[np.ndarray], *, one_sample: bool, sp: Any
) -> TestMethod:
    """Choose a test from the samples' normality.

    Each sample is checked with Shapiro-Wilk on its own, so a difference
    between groups is not mistaken for non-normality.

    Args:
        samples (list[np.ndarray]): One sample per group, or one sample.
        one_sample (bool): Whether this is a test against a reference value.
        sp (Any): The ``scipy.stats`` module.

    Returns:
        TestMethod: ``KRUSKAL`` for more than two samples; otherwise
        ``T_TEST`` if every sample has at least 3 values and passes
        Shapiro-Wilk at 0.05, else ``WILCOXON`` (one sample) or
        ``MANN_WHITNEY`` (two samples).

    """
    if len(samples) > 2:
        return TestMethod.KRUSKAL
    normal = all(
        len(a) >= 3 and float(sp.shapiro(a[:5000]).pvalue) > 0.05 for a in samples
    )
    if normal:
        return TestMethod.T_TEST
    return TestMethod.WILCOXON if one_sample else TestMethod.MANN_WHITNEY


def _run_test(
    method: TestMethod,
    arrays: list[np.ndarray],
    sp: Any,
) -> tuple[float, float]:
    """Dispatch the scipy test for two samples, or Kruskal-Wallis."""
    if method is TestMethod.KRUSKAL:
        stat, pval = sp.kruskal(*arrays)
        return float(stat), float(pval)

    a, b = arrays[0], arrays[1]
    if method is TestMethod.T_TEST:
        stat, pval = sp.ttest_ind(a, b)
    elif method is TestMethod.MANN_WHITNEY:
        stat, pval = sp.mannwhitneyu(a, b, alternative="two-sided")
    elif method is TestMethod.WILCOXON:
        n = min(len(a), len(b))
        stat, pval = sp.wilcoxon(a[:n], b[:n])
    elif method is TestMethod.KS:
        stat, pval = sp.ks_2samp(a, b)
    else:  # chi-square
        stat, pval = sp.chisquare([len(a), len(b)])
    return float(stat), float(pval)
