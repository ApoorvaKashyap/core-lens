"""Statistical analysis namespace for core_lens Result objects."""

from __future__ import annotations

import warnings
from enum import Enum
from itertools import combinations
from typing import TYPE_CHECKING, Any, Sequence, cast

import numpy as np
import polars as pl

from core_lens.errors import check_columns
from core_lens.utils.optional import requires
from core_lens.utils.polars_utils import cached_read_schema, collect_lf, scan_parquet

if TYPE_CHECKING:
    from core_lens.base.result import Result


def _sf(x: object) -> float:
    """Narrow a polars scalar (mean/std/median/quantile return type) to float.

    Polars returns a wide union that includes non-numeric types; mypy cannot
    narrow it automatically. This helper asserts the value is numeric at
    runtime and returns a proper ``float``, or ``nan`` when the value is
    ``None`` (empty series).

    Args:
        x: The scalar value returned by a Polars aggregation.

    Returns:
        float: The numeric value as a float, or NaN if the input is None.

    """
    if x is None:
        return float("nan")
    return float(x)  # type: ignore[arg-type]


class CorrelateMethod(Enum):
    """Correlation methods.

    Attributes:
        PEARSON: Pearson correlation coefficient.
        SPEARMAN: Spearman rank correlation.
        KENDALL: Kendall Tau correlation.

    """

    PEARSON = "pearson"
    SPEARMAN = "spearman"
    KENDALL = "kendall"


class TestMethod(Enum):
    """Statistical hypothesis testing methods.

    Attributes:
        T_TEST: Student's t-test.
        MANN_WHITNEY: Mann-Whitney U test.
        WILCOXON: Wilcoxon signed-rank test.
        KS: Kolmogorov-Smirnov test.
        CHI_SQUARE: Chi-square test.
        KRUSKAL: Kruskal-Wallis H test; always used for more than two groups.

    """

    __test__ = False
    T_TEST = "t-test"
    MANN_WHITNEY = "mann-whitney"
    WILCOXON = "wilcoxon"
    KS = "ks"
    CHI_SQUARE = "chi-square"
    KRUSKAL = "kruskal"


class ChangeMethod(Enum):
    """Methods for calculating change over time.

    Attributes:
        ABSOLUTE: Absolute difference between the values in two single years (default).
        PERCENTAGE: Percentage change between the values in two single years.
        TREND: Linear trend over every year from ``from_period`` to ``to_period``.

    """

    ABSOLUTE = "absolute"
    PERCENTAGE = "percentage"
    TREND = "trend"


class AnomalyCrossMethod(Enum):
    """Methods for detecting cross-sectional anomalies.

    Attributes:
        ZSCORE: Z-score method.
        IQR: Interquartile range method.
        PERCENTILE: Percentile-based method.
        THRESHOLD: Fixed threshold method.

    """

    ZSCORE = "zscore"
    IQR = "iqr"
    PERCENTILE = "percentile"
    THRESHOLD = "threshold"


class AnomalyTsMethod(Enum):
    """Methods for detecting time-series anomalies.

    Attributes:
        STL: Seasonal-Trend decomposition using LOESS.
        CUSUM: Cumulative sum control chart.
        MAD: Median Absolute Deviation.

    """

    STL = "stl"
    CUSUM = "cusum"
    MAD = "mad"


class SimilarityMethod(Enum):
    """Methods for calculating similarity or distance.

    Attributes:
        EUCLIDEAN: Euclidean distance.
        COSINE: Cosine similarity.
        MAHALANOBIS: Mahalanobis distance.
        MANHATTAN: Manhattan distance.

    """

    EUCLIDEAN = "euclidean"
    COSINE = "cosine"
    MAHALANOBIS = "mahalanobis"
    MANHATTAN = "manhattan"


_MIN_OBS: dict[str, int] = {
    "stl": 24,
    "cusum": 8,
    "mad": 8,
    "zscore": 8,
    "iqr": 8,
    "percentile": 8,
    "threshold": 8,
}


class CorrelationError(ValueError):
    """Raised when correlation cannot be computed (e.g. fewer than 2 columns)."""


def _partial_corr(
    df: pl.DataFrame,
    col_a: str,
    col_b: str,
    controls: list[str],
    spearman: bool,
    min_rows: int,
) -> tuple[float, float, int] | None:
    """Partial correlation of ``col_a`` and ``col_b`` given ``controls``.

    Both columns are regressed on ``[1, controls]`` by least squares and the
    residuals are correlated (on ranks for Spearman).

    Args:
        df (pl.DataFrame): Rows to use; rows with any null are dropped.
        col_a (str): First variable.
        col_b (str): Second variable.
        controls (list[str]): Control variables.
        spearman (bool): Rank-transform all columns first.
        min_rows (int): Minimum complete rows required.

    Returns:
        tuple[float, float, int] | None: ``(correlation, p_value, n)``, or
        ``None`` if there are too few rows or a residual is constant.
    """
    with requires("stats"):
        import scipy.stats as sp

    sub = df.select([col_a, col_b, *controls]).drop_nulls()
    n = sub.height
    if n < min_rows:
        return None
    m = sub.to_numpy().astype(float)
    if spearman:
        m = sp.rankdata(m, axis=0)
    design = np.column_stack([np.ones(n), m[:, 2:]])
    resid = m[:, :2] - design @ np.linalg.lstsq(design, m[:, :2], rcond=None)[0]
    if resid[:, 0].std() < 1e-12 or resid[:, 1].std() < 1e-12:
        return None
    r = float(np.corrcoef(resid[:, 0], resid[:, 1])[0, 1])
    dof = n - 2 - len(controls)
    r_safe = min(max(r, -0.9999999), 0.9999999)
    t = r_safe * np.sqrt(dof / (1 - r_safe**2))
    p = float(2.0 * sp.t.sf(abs(t), dof))
    return r, p, n


def _period_bounds(period: int | tuple[int, int], name: str) -> tuple[int, int]:
    """Return ``(start, end)`` for a single year or an inclusive year tuple.

    Raises:
        ValueError: If ``period`` is not an int or a ``(start, end)`` tuple of
            ints with ``start <= end``.
    """
    if isinstance(period, int) and not isinstance(period, bool):
        return period, period
    if (
        isinstance(period, tuple)
        and len(period) == 2
        and all(isinstance(y, int) and not isinstance(y, bool) for y in period)
        and period[0] <= period[1]
    ):
        return period
    raise ValueError(
        f"StatsNamespace.change: {name} must be a year or an inclusive (start, end) "
        f"tuple of years with start <= end, got {period!r}."
    )


def _period_label(bounds: tuple[int, int]) -> str:
    """Return ``"2015-2020"`` for a range, or ``"2021"`` for a single year."""
    start, end = bounds
    return str(start) if start == end else f"{start}-{end}"


class StatsNamespace:
    """Statistical methods on ``result.stats.*``.

    All methods return a fresh :class:`~core_lens.base.result.Result`.
    Computed values always go in ``data``; method parameters go in ``metadata``.
    """

    def __init__(self, result: Result) -> None:
        """Initialize StatsNamespace.

        Args:
            result: The parent Result object this namespace is bound to.
        """
        self._r = result

    def _check_columns(self, cols: Sequence[str | None], method: str) -> None:
        """Raise UnknownColumnError (with close matches) for unknown column names."""

        check_columns(
            [c for c in cols if c is not None],
            self._r.columns,
            f"StatsNamespace.{method}",
        )

    def _with_exprs(
        self, cols: Sequence[str | pl.Expr]
    ) -> tuple["StatsNamespace", list[str], dict[str, str]]:
        """Turn expression arguments into derived columns.

        Args:
            cols (Sequence[str | pl.Expr]): Column names or Polars expressions.

        Returns:
            tuple[StatsNamespace, list[str], dict[str, str]]: The namespace to
            run on (``self`` when every item is a name), the column names to
            use, and ``{name: expression}`` for each derived column.

        Raises:
            TypeError: If an item is neither a string nor an expression.
            ValueError: If an expression has no usable name, or its name
                clashes with an existing column or another expression.
            core_lens.errors.UnknownColumnError: If an expression reads an
                unknown column.

        """
        names: list[str] = []
        derived: dict[str, pl.Expr] = {}
        for c in cols:
            if isinstance(c, str):
                names.append(c)
                continue
            if not isinstance(c, pl.Expr):
                raise TypeError(
                    f"StatsNamespace: expected a column name or a Polars expression, got {c!r}."
                )
            if c.meta.is_column():
                names.append(c.meta.output_name())
                continue
            try:
                name = c.meta.output_name()
            except pl.exceptions.PolarsError:
                name = ""
            if not name or name in self._r.columns or name in derived:
                raise ValueError(
                    f"StatsNamespace: name the expression {c} with .alias('<new name>'); "
                    f"its output name {name!r} is missing or already used."
                )
            derived[name] = c
            names.append(name)

        if not derived:
            return self, names, {}
        result = self._r
        for name, expr in derived.items():
            result = result.derive(name, expr)
        return StatsNamespace(result), names, {n: str(e) for n, e in derived.items()}

    @staticmethod
    def _record_exprs(out: Result, exprs: dict[str, str]) -> Result:
        """Add ``metadata["expressions"]`` to a stats result."""
        out.metadata = {**out.metadata, "expressions": exprs}
        return out

    def _numeric_cols(self) -> list[str]:
        return [c for c, dtype in self._r.schema.items() if dtype.is_numeric()]

    def _year_col(self) -> str | None:
        """Return the year column of this result, or ``None`` if it has none."""
        schema = self._r.schema
        if "year" in schema:
            return "year"
        col = self._r.entity.schema_profile.annual_time_col
        return col if col is not None and col in schema else None

    def _collect(self, *cols: str | None) -> pl.DataFrame:
        """Collect only the named columns, so Parquet reads skip the rest.

        ``None`` entries and names absent from the result are ignored;
        duplicates are kept once, in first-seen order.
        """
        schema = self._r.schema
        keep = [c for c in dict.fromkeys(cols) if c is not None and c in schema]
        return collect_lf(self._r.lazy().select(keep))

    def describe(
        self,
        columns: Sequence[str | pl.Expr] | None = None,
        by: str = "column",
    ) -> Result:
        r"""Per-column or per-entity descriptive statistics.

        Uses polars' in-built methods for mean, std, min, max, quantiles etc.

        Args:
            columns (Sequence[str | pl.Expr] | None, optional): Numeric columns to describe,
                or named Polars expressions (``(pl.col("a") / pl.col("b")).alias("ratio")``).
                Defaults to all numeric cols.
            by (str, optional): ``"column"`` (one row per column, design default) or
                ``"entity"`` (one row per entity with mean/std per column).

        Returns:
            Result: New :class:`~core_lens.base.result.Result` with descriptive stats.

        Raises:
            ValueError: If ``by`` is not ``\"column\"`` or ``\"entity\"``.

        """
        names: list[str] | None = None
        if columns is not None:
            ns, names, derived = self._with_exprs(columns)
            if derived:
                return self._record_exprs(ns.describe(names, by=by), derived)
        self._check_columns(names or [], "describe")
        cols = names if names is not None else self._numeric_cols()
        df = self._collect(*self._r.key_cols[:1], *cols)
        if by == "column":
            rows = []
            for col in cols:
                s = df[col].drop_nulls()
                n = len(s)
                rows.append(
                    {
                        "column": col,
                        "count": n,
                        "mean": float(cast(float, s.mean())) if n > 0 else None,
                        "std": float(cast(float, s.std())) if n > 1 else None,
                        "min": float(cast(float, s.min())) if n > 0 else None,
                        "p25": float(cast(float, s.quantile(0.25))) if n > 0 else None,
                        "median": float(cast(float, s.median())) if n > 0 else None,
                        "p75": float(cast(float, s.quantile(0.75))) if n > 0 else None,
                        "max": float(cast(float, s.max())) if n > 0 else None,
                    }
                )
            data = pl.DataFrame(rows)

        elif by == "entity":
            key = self._r.key_cols[0]
            exprs = []
            for col in cols:
                exprs.append(pl.col(col).mean().alias(f"{col}_mean"))
                exprs.append(pl.col(col).std().alias(f"{col}_std"))
            data = df.group_by(key).agg(exprs).sort(key)

        else:
            raise ValueError(
                f"StatsNamespace.describe: Unknown by={by!r}. Valid options: 'column', 'entity'."
            )

        return self._r._replace(data=data, has_geometry=False, metadata={})

    def correlate(
        self,
        columns: Sequence[str | pl.Expr],
        method: CorrelateMethod = CorrelateMethod.PEARSON,
        across: str = "entity",
        group_by: str | None = None,
        min_obs: int = 3,
        controls: Sequence[str | pl.Expr] | None = None,
    ) -> "Result":
        """Compute pairwise correlations between columns.

        Correlations are computed with ``scipy.stats`` and returned as a
        :class:`~core_lens.base.result.Result` whose ``data`` is a Polars
        ``DataFrame``. Two modes are supported:

        * **Pooled** (``group_by is None``): all rows are treated as one
        observation set and a single correlation is computed per column pair.
        * **Per-entity** (``group_by`` set): the result is grouped by the given
        key column (e.g. ``"mws_id"``) and one correlation is computed per
        entity across its remaining rows (typically its time series). This is
        what enables questions such as "which MWS show the strongest
        dependence of cropping intensity on annual rainfall?".

        Args:
            columns: Column names, or named Polars expressions, to correlate.
                Must contain at least two
                entries. In pooled mode every pair is computed; in per-entity
                mode the first two columns are used as the pair.
            method: The correlation coefficient to compute. One of
                :class:`CorrelateMethod` (``PEARSON``, ``SPEARMAN``, ``KENDALL``).
            across: ``"entity"`` or ``"time"``. Recorded in result metadata to
                describe the intended axis of the relationship.
            group_by: Optional key column to compute one correlation per group
                (e.g. ``"mws_id"``). When ``None``, the pooled behaviour is
                preserved for backward compatibility.
            min_obs: Minimum number of non-null observations required per group
                (per-entity mode) or overall (pooled mode) before a correlation
                is computed. Groups below this threshold are skipped.
            controls: Optional columns (or named expressions) to control for
                (partial correlation).
                Each column of a pair is regressed on the controls by ordinary
                least squares and the residuals are correlated; for
                ``SPEARMAN`` all columns are ranked first.  The p-value uses a
                t-test with ``n - 2 - len(controls)`` degrees of freedom, and
                at least ``len(controls) + 3`` complete rows are needed.  Not
                available for ``KENDALL``.

        Returns:
            Result: A :class:`~core_lens.base.result.Result` whose ``data``
                DataFrame has the following columns:

                * Pooled mode: ``column_a | column_b | correlation | p_value``
                * Per-entity mode: ``{group_by} | correlation | p_value | n_obs``

                With ``controls``, ``n_obs`` (complete rows used) is also
                added in pooled mode and ``metadata["controls"]`` lists them.

                Geometry is dropped (``has_geometry=False``).

        Raises:
            CorrelationError: If fewer than two columns are supplied.
            ValueError: If ``method`` is not a valid :class:`CorrelateMethod`,
                if ``group_by`` is set but the column is not present in the
                underlying data, or if ``controls`` is combined with
                ``KENDALL`` or overlaps ``columns``.

        Examples:
            Pooled correlation across all MWS in the AoI::

                result = aoi.mws.annual.stats.correlate(
                    columns=["dw_precipitation", "ci_cropping_intensity"],
                    method=CorrelateMethod.PEARSON,
                )
                print(result.data.collect(engine="in-memory"))

            Per-MWS correlation, ranked by strength of dependence::

                top5 = (
                    aoi.mws.annual.stats
                    .correlate(
                        columns=["dw_precipitation", "ci_cropping_intensity"],
                        method=CorrelateMethod.PEARSON,
                        group_by="mws_id",
                        min_obs=3,
                    )
                    .data
                    .with_columns(pl.col("correlation").abs().alias("abs_corr"))
                    .sort("abs_corr", descending=True)
                    .select("mws_id", "correlation", "p_value", "n_obs")
                    .limit(5)
                    .collect(engine="in-memory")
                )
                print(top5)

            Rainfall and storage change, controlling for irrigation::

                aoi.mws.annual.stats.correlate(
                    ["dw_precipitation", "delta_g"], controls=["irrigated_area"]
                )
        """
        ns, names, exprs = self._with_exprs([*columns, *(controls or [])])
        if exprs:
            out = ns.correlate(
                names[: len(columns)],
                method=method,
                across=across,
                group_by=group_by,
                min_obs=min_obs,
                controls=names[len(columns) :] or None,
            )
            return self._record_exprs(out, exprs)
        columns = names[: len(columns)]
        controls = names[len(columns) :] or None
        self._check_columns([*columns, group_by, *(controls or [])], "correlate")
        if len(columns) < 2:
            raise CorrelationError(
                f"StatsNamespace.correlate: Requires at least 2 columns, got {len(columns)}."
            )
        if not isinstance(method, CorrelateMethod):
            raise ValueError(
                f"StatsNamespace.correlate: method must be a CorrelateMethod. "
                f"Valid options: {[e.name for e in CorrelateMethod]}."
            )
        if controls:
            return self._partial_correlate(
                columns, method, across, group_by, min_obs, controls
            )

        with requires("stats"):
            import scipy.stats as sp

        lf = (
            self._r.lazy()
        )  # LazyFrame — stays lazy until an explicit collect boundary below

        def _t_pvals(corr_col: "pl.Expr", n_col: "pl.Expr") -> "pl.Expr":
            r_safe = corr_col.clip(-0.9999999, 0.9999999)
            return (corr_col * ((n_col - 2) / (1 - r_safe**2)).sqrt()).alias("t_stat")

        # Per-entity mode
        if group_by is not None:
            # Schema check only — does NOT execute the query plan.
            if group_by not in lf.collect_schema().names():
                raise ValueError(
                    f"StatsNamespace.correlate: group_by column '{group_by}' "
                    f"not found in data. Available: {lf.collect_schema().names()}"
                )

            col_a, col_b = columns[0], columns[1]

            if method in (CorrelateMethod.PEARSON, CorrelateMethod.SPEARMAN):
                # Fully lazy path: rank (if Spearman) -> group_by -> agg -> filter.
                # No collect until the very end, where scipy needs numpy anyway.
                # Only complete pairs count: pl.corr skips nulls, so n_obs and
                # the Spearman ranks must be taken over the same rows.
                lf = lf.filter(
                    pl.col(col_a).is_not_null() & pl.col(col_b).is_not_null()
                )
                if method is CorrelateMethod.SPEARMAN:
                    src = lf.with_columns(
                        pl.col(col_a)
                        .rank(method="average")
                        .over(group_by)
                        .alias("__a"),
                        pl.col(col_b)
                        .rank(method="average")
                        .over(group_by)
                        .alias("__b"),
                    )
                    a_col, b_col = "__a", "__b"
                else:
                    src, a_col, b_col = lf, col_a, col_b

                lazy_result = (
                    src.group_by(group_by)
                    .agg(
                        pl.corr(pl.col(a_col), pl.col(b_col), method="pearson").alias(
                            "correlation"
                        ),
                        pl.len().alias("n_obs"),
                    )
                    .filter(pl.col("correlation").is_finite())
                    .filter(pl.col("n_obs") >= min_obs)
                    .with_columns(_t_pvals(pl.col("correlation"), pl.col("n_obs")))
                    .filter(pl.col("t_stat").is_finite())
                )

                # --- single collect boundary: scipy.t.sf needs eager numpy ---
                result = lazy_result.collect(engine="in-memory")
                t_vals = result["t_stat"].to_numpy()
                df_vals = result["n_obs"].to_numpy() - 2
                p_vals = 2.0 * sp.t.sf(np.abs(t_vals), df_vals)
                result = result.with_columns(
                    pl.Series("p_value", np.atleast_1d(p_vals))
                )

                data = result.select([group_by, "correlation", "p_value", "n_obs"])

            else:
                # Kendall: scipy has no batched/lazy equivalent, so this branch
                # is inherently eager. Collect ONCE here — not scattered filters.
                df = lf.select(dict.fromkeys([group_by, col_a, col_b])).collect(
                    engine="in-memory"
                )
                rows: list[dict[str, Any]] = []
                for sub_full in df.partition_by(group_by):
                    key = sub_full[group_by][0]
                    sub = sub_full.select([col_a, col_b]).drop_nulls()
                    a = sub[col_a].to_numpy().astype(float)
                    b = sub[col_b].to_numpy().astype(float)
                    n = len(a)
                    if n < min_obs or a.std() == 0 or b.std() == 0:
                        continue
                    corr, pval = sp.kendalltau(a, b)
                    rows.append(
                        {
                            group_by: key,
                            "correlation": float(cast(float, corr)),
                            "p_value": float(cast(float, pval)),
                            "n_obs": n,
                        }
                    )
                data = pl.DataFrame(rows)

            metadata: dict[str, Any] = {
                "method": method.value,
                "columns": [col_a, col_b],
                "across": across,
                "group_by": group_by,
                "min_obs": min_obs,
                "n_entities_computed": len(data),
            }
            return self._r._replace(data=data, has_geometry=False, metadata=metadata)

        # Pooled mode — eager needed regardless (scipy.pearsonr/spearmanr/
        # kendalltau all take raw numpy arrays). Collect ONCE here.
        df = lf.select(columns).collect(engine="in-memory")
        n_obs = len(df)

        rows = []
        for col_a, col_b in combinations(columns, 2):
            sub = df.select([col_a, col_b]).drop_nulls()
            a = sub[col_a].to_numpy().astype(float)
            b = sub[col_b].to_numpy().astype(float)
            if len(a) < min_obs or a.std() == 0 or b.std() == 0:
                continue
            if method is CorrelateMethod.PEARSON:
                corr, pval = sp.pearsonr(a, b)
            elif method is CorrelateMethod.SPEARMAN:
                corr, pval = sp.spearmanr(a, b)
            else:
                corr, pval = sp.kendalltau(a, b)
            rows.append(
                {
                    "column_a": col_a,
                    "column_b": col_b,
                    "correlation": float(cast(float, corr)),
                    "p_value": float(cast(float, pval)),
                }
            )

        data = pl.DataFrame(rows)
        metadata = {
            "method": method.value,
            "columns": columns,
            "across": across,
            "n_observations": n_obs,
        }
        return self._r._replace(data=data, has_geometry=False, metadata=metadata)

    def _partial_correlate(
        self,
        columns: list[str],
        method: CorrelateMethod,
        across: str,
        group_by: str | None,
        min_obs: int,
        controls: list[str],
    ) -> "Result":
        """Partial correlation for :meth:`correlate` with ``controls`` set.

        Returns:
            Result: Same layout as :meth:`correlate`, plus ``n_obs`` in pooled mode.

        Raises:
            ValueError: For ``KENDALL`` or when ``controls`` overlaps ``columns``.
        """
        if method is CorrelateMethod.KENDALL:
            raise ValueError(
                "StatsNamespace.correlate: controls are not supported for KENDALL; "
                "use PEARSON or SPEARMAN."
            )
        overlap = sorted(set(columns) & set(controls))
        if overlap:
            raise ValueError(
                f"StatsNamespace.correlate: {overlap} appear in both columns and controls."
            )

        spearman = method is CorrelateMethod.SPEARMAN
        need = max(min_obs, len(controls) + 3)
        df = self._collect(group_by, *columns, *controls)
        metadata: dict[str, Any] = {
            "method": method.value,
            "across": across,
            "controls": list(controls),
            "min_obs": min_obs,
        }

        if group_by is not None:
            col_a, col_b = columns[0], columns[1]
            rows: list[dict[str, Any]] = []
            for sub in df.partition_by(group_by):
                stat = _partial_corr(sub, col_a, col_b, controls, spearman, need)
                if stat is not None:
                    rows.append(
                        {
                            group_by: sub[group_by][0],
                            "correlation": stat[0],
                            "p_value": stat[1],
                            "n_obs": stat[2],
                        }
                    )
            data = pl.DataFrame(
                rows,
                schema={
                    group_by: df.schema[group_by],
                    "correlation": pl.Float64,
                    "p_value": pl.Float64,
                    "n_obs": pl.Int64,
                },
            )
            metadata |= {
                "columns": [col_a, col_b],
                "group_by": group_by,
                "n_entities_computed": data.height,
            }
            return self._r._replace(data=data, has_geometry=False, metadata=metadata)

        pooled: list[dict[str, Any]] = []
        for col_a, col_b in combinations(columns, 2):
            stat = _partial_corr(df, col_a, col_b, controls, spearman, need)
            if stat is not None:
                pooled.append(
                    {
                        "column_a": col_a,
                        "column_b": col_b,
                        "correlation": stat[0],
                        "p_value": stat[1],
                        "n_obs": stat[2],
                    }
                )
        data = pl.DataFrame(
            pooled,
            schema={
                "column_a": pl.String,
                "column_b": pl.String,
                "correlation": pl.Float64,
                "p_value": pl.Float64,
                "n_obs": pl.Int64,
            },
        )
        metadata |= {"columns": columns, "n_observations": df.height}
        return self._r._replace(data=data, has_geometry=False, metadata=metadata)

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

    def change(
        self,
        column: str | pl.Expr,
        from_period: int | tuple[int, int],
        to_period: int | tuple[int, int],
        method: ChangeMethod = ChangeMethod.ABSOLUTE,
    ) -> Result:
        """Change between two years or two multi-year periods per entity.

        *Absolute* (the default) and *percentage* compare the value in
        ``from_period`` with the value in ``to_period``.  Each period is a single
        year or an inclusive ``(start, end)`` tuple of years; for a tuple the
        entity's mean over the years in it is used, e.g. "2023 against its
        2015–2020 baseline"::

            res.stats.change("ndvi", from_period=(2015, 2020), to_period=2023)

        *Trend* fits a linear regression over every year in
        ``[from_period, to_period]`` inclusive and takes single years only.

        Values are first averaged to one row per entity per year (and per
        ``season`` for *absolute* / *percentage*, when that column is present).
        On annual data with one row per entity-year this is a no-op; on
        sub-annual data it compares yearly (or seasonal-yearly) means instead
        of pairing every observation in one year with every observation in the
        other.  ``metadata["aggregated_to_year"]`` is ``True`` when any
        averaging took place.

        Args:
            column (str | pl.Expr): Value column, or a named Polars expression, to compute
                change for.
            from_period (int | tuple[int, int]): Start year, or inclusive
                ``(start, end)`` baseline period (absolute / percentage only).
            to_period (int | tuple[int, int]): End year, or inclusive
                ``(start, end)`` comparison period (absolute / percentage only).
            method (ChangeMethod, optional): A :class:`~core_lens.base.namespaces.stats.ChangeMethod`
                enum value. Defaults to ``ChangeMethod.ABSOLUTE``.

        Returns:
            Result: For *absolute* / *percentage* with single years: data has
            ``key_col [| season] | year_from | year_to | value_from | value_to | change | pct_change``.
            When either period is a tuple, ``year_from`` / ``year_to`` are
            replaced by ``period_from`` / ``period_to`` (strings such as
            ``"2015-2020"``) and ``n_from`` / ``n_to`` (years with data in each
            period) are added after the values.  Only entities with data in both
            periods are kept.
            For *trend*: ``key_col | year_from | year_to | slope | r_squared | direction``
            (entities with fewer than 2 non-null years are skipped).

        Raises:
            ValueError: If ``method`` is not recognised, the year column is
                absent, a period is malformed, or *trend* is given a tuple.

        Under the hood:
            - Absolute and Percentage methods use native Polars expressions.
            - Trend fits an ordinary least-squares line per entity in one Polars
              ``group_by`` (slope = cov(year, value) / var(year)); it matches
              ``scipy.stats.linregress``.

        """
        ns, (column,), exprs = self._with_exprs([column])
        if exprs:
            return self._record_exprs(
                ns.change(column, from_period, to_period, method=method), exprs
            )
        self._check_columns([column], "change")
        if not isinstance(method, ChangeMethod):
            raise ValueError(
                f"StatsNamespace.change: method must be a ChangeMethod. Valid options: {[e.name for e in ChangeMethod]}."
            )

        from_bounds = _period_bounds(from_period, "from_period")
        to_bounds = _period_bounds(to_period, "to_period")
        is_multi_year = not (
            isinstance(from_period, int) and isinstance(to_period, int)
        )
        if method is ChangeMethod.TREND and is_multi_year:
            raise ValueError(
                "StatsNamespace.change: method=TREND takes single years; pass "
                "from_period=<first year> and to_period=<last year>."
            )

        key = self._r.key_cols[0]
        year_col = self._year_col()
        if year_col is None:
            raise ValueError(
                "StatsNamespace.change: Requires an integer 'year' column, available on annual "
                "and sub-annual results but not on static results."
            )

        is_point_change = method in (ChangeMethod.ABSOLUTE, ChangeMethod.PERCENTAGE)
        join_keys = [key]
        if is_point_change and "season" in self._r.schema:
            join_keys.append("season")

        lo = min(from_bounds[0], to_bounds[0])
        hi = max(from_bounds[1], to_bounds[1])
        df = collect_lf(
            self._r.lazy()
            .select(list(dict.fromkeys([*join_keys, year_col, column])))
            .filter(pl.col(year_col).is_between(lo, hi))
        )

        # Collapse to one row per entity(-season)-year so sub-annual data does
        # not produce a many-to-many join (abs/pct) or over-weight dense years
        # (trend).  A no-op on annual data with unique entity-years.
        group_cols = join_keys + [year_col]
        n_before = df.height
        df = df.group_by(group_cols, maintain_order=True).agg(pl.col(column).mean())
        aggregated_to_year = df.height < n_before

        if is_point_change:

            def _period_values(bounds: tuple[int, int], side: str) -> pl.DataFrame:
                return (
                    df.filter(pl.col(year_col).is_between(*bounds))
                    .group_by(join_keys, maintain_order=True)
                    .agg(
                        pl.col(column).mean().alias(f"value_{side}"),
                        pl.col(column).count().alias(f"n_{side}"),
                    )
                )

            joined = (
                _period_values(from_bounds, "from")
                .join(
                    _period_values(to_bounds, "to"),
                    on=join_keys,
                    how="inner",
                    maintain_order="left",
                )
                .with_columns(
                    (pl.col("value_to") - pl.col("value_from")).alias("change"),
                    (
                        (pl.col("value_to") - pl.col("value_from"))
                        / pl.col("value_from")
                        * 100
                    ).alias("pct_change"),
                )
            )

            if is_multi_year:
                joined = joined.with_columns(
                    pl.lit(_period_label(from_bounds)).alias("period_from"),
                    pl.lit(_period_label(to_bounds)).alias("period_to"),
                )
                label_cols = ["period_from", "period_to"]
                value_cols = ["value_from", "value_to", "n_from", "n_to"]
            else:
                joined = joined.with_columns(
                    pl.lit(from_period).alias("year_from").cast(pl.Int32),
                    pl.lit(to_period).alias("year_to").cast(pl.Int32),
                )
                label_cols = ["year_from", "year_to"]
                value_cols = ["value_from", "value_to"]

            data = joined.select(
                join_keys + label_cols + value_cols + ["change", "pct_change"]
            )

        else:  # trend
            period_df = df.filter(
                pl.col(year_col).is_between(from_bounds[0], to_bounds[1])
            )
            # Least-squares slope = cov(x, y) / var(x) per entity, in one
            # group_by; r_squared is NaN when y is constant, as in linregress.
            x = pl.col(year_col).cast(pl.Float64)
            y = pl.col(column).cast(pl.Float64)
            data = (
                period_df.drop_nulls(column)
                .group_by(key)
                .agg(
                    pl.len().alias("_n"),
                    (pl.cov(x, y) / x.var()).alias("slope"),
                    pl.corr(x, y).alias("_r"),
                )
                .filter(pl.col("_n") >= 2)
                .sort(key)
                .select(
                    key,
                    pl.lit(from_bounds[0], dtype=pl.Int64).alias("year_from"),
                    pl.lit(to_bounds[1], dtype=pl.Int64).alias("year_to"),
                    "slope",
                    (pl.col("_r") ** 2).fill_null(float("nan")).alias("r_squared"),
                    pl.when(pl.col("slope") > 0)
                    .then(pl.lit("increasing"))
                    .when(pl.col("slope") < 0)
                    .then(pl.lit("decreasing"))
                    .otherwise(pl.lit("stable"))
                    .alias("direction"),
                )
            )

        metadata: dict[str, Any] = {
            "method": method.value if method is not None else None,
            "column": column,
            "from_period": from_period,
            "to_period": to_period,
            "aggregated_to_year": aggregated_to_year,
        }
        return self._r._replace(data=data, has_geometry=False, metadata=metadata)

    import warnings

    def anomaly(
        self,
        column: str | pl.Expr,
        mode: str,
        method: AnomalyCrossMethod | AnomalyTsMethod,
        baseline: tuple[int, int] | None = None,
        target_years: tuple[int, int] | None = None,
        threshold: float = 2.0,
        min_obs: int | None = None,
    ) -> Result:
        """Anomaly detection in cross-sectional or timeseries mode.

        Args:
            column (str | pl.Expr): Value column, or a named Polars expression, to analyse.
            mode (str): ``"cross_sectional"`` or ``"timeseries"``.
            method (AnomalyCrossMethod | AnomalyTsMethod): Enum value for detection method.
            baseline (tuple[int, int] | None, optional): ``(from_year, to_year)`` inclusive,
                used as the reference/"normal" period. Required for timeseries; optional
                for cross-sectional.
            target_years (tuple[int, int] | None, optional): ``(from_year, to_year)`` inclusive,
                years actually scored. Timeseries: defaults to "everything after
                ``baseline[1]``" if omitted. Cross-sectional: defaults to all rows.
                Must not overlap ``baseline``.
            threshold (float, optional): Sigma / score threshold for anomaly flag (default 2.0).
            min_obs (int | None, optional): Minimum non-null baseline observations required
                (per entity in ``"timeseries"`` mode, or overall in ``"cross_sectional"``
                mode). Defaults to 8 for MAD/CUSUM/cross-sectional methods and 24 for STL.
                For annual series with short baselines (e.g. 5–6 years), pass an explicit
                value such as ``min_obs=5``.

        Returns:
            Result: data has ``key_col | anomaly_score | is_anomaly`` (cross-sectional) or
            ``key_col | <time_col> | anomaly_score | is_anomaly`` (timeseries, baseline
            excluded, restricted to ``target_years`` if given). ``<time_col>`` is the
            finer-grained date/period column when the data is sub-annual, falling back
            to plain ``year`` for annual data. ``metadata`` includes ``n_entities_dropped``.

        Raises:
            ValueError: If ``mode``/``method`` invalid, ``min_obs < 1``, observation count
                too low (including when all entities are dropped in timeseries mode), or
                ``baseline`` and ``target_years`` overlap.

        Notes:
            **STL fitting scope.** For ``AnomalyTsMethod.STL`` the decomposition
            (trend + seasonal + remainder) is fit on the *entire* series of each entity,
            baseline and target years together. ``baseline`` is used only to calibrate the scale (standard deviation) of the remainder; ``target_years`` selects which points are scored. Scores are ``remainder / baseline_remainder_std``.

            Because target observations take part in the fit, the trend and seasonal components can partly absorb target-period anomalies, shrinking the remainder and lowering the score. The effect grows with the size and duration of the anomaly; a sustained shift can be absorbed almost entirely into the trend. Scores therefore measure deviation from a locally fitted trend and seasonal pattern, not from the baseline's "normal" behaviour, and the method is conservative: it may miss anomalies but is unlikely to over-flag them.

            A stricter alternative is to fit on the baseline only and forecast the target period (e.g. ``statsmodels.tsa.forecasting.stl.STLForecast``), scoring forecast errors against the baseline error spread. This is not implemented.

            For sub-annual data, residuals are matched to rows by the finer time column (``date``/``period``), not by year, so each observation gets its own score.
        """
        ns, (column,), exprs = self._with_exprs([column])
        if exprs:
            out = ns.anomaly(
                column,
                mode=mode,
                method=method,
                baseline=baseline,
                target_years=target_years,
                threshold=threshold,
                min_obs=min_obs,
            )
            return self._record_exprs(out, exprs)
        self._check_columns([column], "anomaly")
        if min_obs is not None and min_obs < 1:
            raise ValueError(
                f"StatsNamespace.anomaly: min_obs must be >= 1, got {min_obs}."
            )

        if baseline is not None and target_years is not None:
            b_lo, b_hi = baseline
            t_lo, t_hi = target_years
            if b_lo <= t_hi and t_lo <= b_hi:
                raise ValueError(
                    f"StatsNamespace.anomaly: baseline={baseline} and "
                    f"target_years={target_years} overlap. They must be disjoint."
                )

        key = self._r.key_cols[0]
        df = self._collect(
            key, column, "year", self._year_col(), "date", "period", "period_start"
        )

        if mode == "cross_sectional":
            if not isinstance(method, AnomalyCrossMethod):
                raise ValueError(
                    f"StatsNamespace.anomaly: mode 'cross_sectional' does not support method {method!r}. "
                    f"Valid options: {[e.name for e in AnomalyCrossMethod]}."
                )

            has_year = "year" in df.columns

            if baseline is not None and has_year:
                ref_vals = (
                    df.filter(pl.col("year").is_between(baseline[0], baseline[1]))[
                        column
                    ]
                    .drop_nulls()
                    .to_numpy()
                    .astype(float)
                )
            else:
                ref_vals = df[column].drop_nulls().to_numpy().astype(float)

            effective_min_obs = (
                min_obs if min_obs is not None else _MIN_OBS[method.value]
            )
            if len(ref_vals) < effective_min_obs:
                raise ValueError(
                    f"StatsNamespace.anomaly: method {method!r} requires at least {effective_min_obs} baseline observations, "
                    f"but only got {len(ref_vals)}."
                )

            eval_df = df
            if target_years is not None and has_year:
                eval_df = df.filter(
                    pl.col("year").is_between(target_years[0], target_years[1])
                )
            all_vals = eval_df[column].to_numpy().astype(float)

            if method is AnomalyCrossMethod.ZSCORE:
                _rs = pl.Series(ref_vals)
                mean = _sf(_rs.mean())
                std = _sf(_rs.std(ddof=1))
                scores = (all_vals - mean) / (std or 1.0)
                flags = np.abs(scores) > threshold
                meta: dict[str, Any] = {
                    "mode": "cross_sectional",
                    "method": "zscore",
                    "baseline": baseline,
                    "target_years": target_years,
                    "baseline_mean": mean,
                    "baseline_std": std,
                }

            elif method is AnomalyCrossMethod.IQR:
                _rs = pl.Series(ref_vals)
                q1, q3 = _sf(_rs.quantile(0.25)), _sf(_rs.quantile(0.75))
                iqr = q3 - q1
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                scores = (all_vals - _sf(_rs.median())) / (iqr or 1.0)
                flags = (all_vals < lo) | (all_vals > hi)
                meta = {
                    "mode": "cross_sectional",
                    "method": "iqr",
                    "baseline": baseline,
                    "target_years": target_years,
                    "baseline_mean": _sf(_rs.mean()),
                    "q1": q1,
                    "q3": q3,
                    "iqr": iqr,
                }

            elif method is AnomalyCrossMethod.PERCENTILE:
                _rs = pl.Series(ref_vals)
                lo, hi = _sf(_rs.quantile(0.05)), _sf(_rs.quantile(0.95))
                std = _sf(_rs.std()) or 1.0
                scores = (all_vals - _sf(_rs.median())) / std
                flags = (all_vals < lo) | (all_vals > hi)
                meta = {
                    "mode": "cross_sectional",
                    "method": "percentile",
                    "baseline": baseline,
                    "target_years": target_years,
                    "baseline_mean": _sf(_rs.mean()),
                    "lower_pct": lo,
                    "upper_pct": hi,
                }

            else:  # threshold
                mean = _sf(pl.Series(ref_vals).mean())
                scores = all_vals - mean
                flags = np.abs(scores) > threshold
                meta = {
                    "mode": "cross_sectional",
                    "method": "threshold",
                    "baseline": baseline,
                    "target_years": target_years,
                    "baseline_mean": mean,
                    "threshold": threshold,
                }

            data = eval_df.select(pl.col(key)).with_columns(
                pl.Series("anomaly_score", scores, dtype=pl.Float64),
                pl.Series("is_anomaly", flags, dtype=pl.Boolean),
            )

        elif mode == "timeseries":
            if not isinstance(method, AnomalyTsMethod):
                raise ValueError(
                    f"StatsNamespace.anomaly: mode 'timeseries' does not support method {method!r}. "
                    f"Valid options: {[e.name for e in AnomalyTsMethod]}."
                )
            if baseline is None:
                raise ValueError(
                    "StatsNamespace.anomaly: mode 'timeseries' requires a defined baseline=(from_year, to_year)."
                )

            year_col = self._year_col()
            if year_col is None:
                raise ValueError(
                    "StatsNamespace.anomaly: mode 'timeseries' requires a year/time column. "
                    "Ensure data is at annual or sub_annual resolution."
                )

            # Finer-grained time column for sub-annual data, if present.
            # `year_col` still drives baseline/target-year windowing regardless.
            date_col = next(
                (c for c in ("date", "period", "period_start") if c in df.columns), None
            )
            output_time_col = date_col or year_col

            effective_min_obs = (
                min_obs if min_obs is not None else _MIN_OBS[method.value]
            )
            n_dropped = 0
            n_kept = 0

            # ---- MAD: fully vectorized, no per-entity loop ----
            if method is AnomalyTsMethod.MAD:
                base_df = df.filter(
                    pl.col(year_col).is_between(baseline[0], baseline[1])
                )
                counts = base_df.group_by(key).agg(
                    pl.col(column).drop_nulls().len().alias("_n")
                )
                valid_keys = counts.filter(pl.col("_n") >= effective_min_obs).select(
                    key
                )
                n_kept = valid_keys.height
                n_dropped = counts.height - n_kept

                med_df = (
                    base_df.join(valid_keys, on=key, maintain_order="left")
                    .group_by(key)
                    .agg(pl.col(column).median().alias("_med"))
                )
                mad_df = (
                    base_df.join(valid_keys, on=key, maintain_order="left")
                    .join(med_df, on=key, maintain_order="left")
                    .with_columns(
                        (pl.col(column) - pl.col("_med")).abs().alias("_absdev")
                    )
                    .group_by(key)
                    .agg(pl.col("_absdev").median().alias("_mad"))
                )
                stats_df = med_df.join(
                    mad_df, on=key, maintain_order="left"
                ).with_columns(
                    (pl.col("_mad") * 1.4826).clip(lower_bound=1e-12).alias("_scale")
                )

                eval_df = (
                    df.filter(pl.col(year_col) > baseline[1])
                    if target_years is None
                    else df.filter(
                        pl.col(year_col).is_between(target_years[0], target_years[1])
                    )
                )

                data = (
                    eval_df.join(stats_df, on=key, how="inner", maintain_order="left")
                    .with_columns(
                        ((pl.col(column) - pl.col("_med")) / pl.col("_scale")).alias(
                            "anomaly_score"
                        ),
                    )
                    .with_columns(
                        (pl.col("anomaly_score").abs() > threshold).alias("is_anomaly")
                    )
                    .select(key, output_time_col, "anomaly_score", "is_anomaly")
                    .drop_nulls("anomaly_score")
                )

            # ---- CUSUM / STL: inherently sequential/per-entity, partition_by instead of filter-loop ----
            else:
                if method is AnomalyTsMethod.STL:
                    # Imported once here: inside the per-entity try a missing
                    # package would only show up as a warning per entity.
                    with requires("stats"):
                        from statsmodels.tsa.seasonal import STL  # type: ignore[import-untyped]
                rows: list[dict[str, Any]] = []
                sort_cols = list(dict.fromkeys([year_col, output_time_col]))
                for sub in df.sort(sort_cols).partition_by(key, maintain_order=True):
                    eid = sub[key][0]
                    base_vals = (
                        sub.filter(
                            pl.col(year_col).is_between(baseline[0], baseline[1])
                        )[column]
                        .drop_nulls()
                        .to_numpy()
                        .astype(float)
                    )
                    if len(base_vals) < effective_min_obs:
                        n_dropped += 1
                        continue
                    n_kept += 1

                    if target_years is not None:
                        eval_sub = sub.filter(
                            pl.col(year_col).is_between(
                                target_years[0], target_years[1]
                            )
                        )
                    else:
                        eval_sub = sub.filter(pl.col(year_col) > baseline[1])
                    eval_sub = eval_sub.filter(pl.col(column).is_not_null())

                    eval_vals = eval_sub[column].to_numpy().astype(float)
                    eval_years_lookup = eval_sub[
                        year_col
                    ].to_list()  # for baseline/dict matching
                    eval_times = eval_sub[
                        output_time_col
                    ].to_list()  # for display in output

                    ts_scores: list[float] = []
                    ts_flags: list[bool] = []

                    if method is AnomalyTsMethod.CUSUM:
                        mean = _sf(pl.Series(base_vals).mean())
                        std = _sf(pl.Series(base_vals).std(ddof=1)) or 1.0
                        k, h = 0.5 * std, threshold * std
                        cp, cn = 0.0, 0.0
                        for v in eval_vals:
                            cp = max(0.0, cp + v - mean - k)
                            cn = max(0.0, cn - v + mean - k)
                            s = max(cp, cn)
                            ts_scores.append(s)
                            ts_flags.append(s > h)

                    else:  # STL
                        full = sub.filter(pl.col(column).is_not_null())
                        full_vals = full[column].to_numpy().astype(float)
                        full_years = full[year_col].to_list()
                        full_times = full[output_time_col].to_list()

                        period = (
                            26 if len(full_vals) >= 52 else max(2, len(full_vals) // 2)
                        )
                        min_required = 2 * period
                        # min_reliable = (
                        #     3 * period
                        # )  # want ~3 cycles minimum for a trustworthy seasonal fit, not just 2

                        # if len(full_vals) < min_reliable:
                        #     warnings.warn(
                        #         f"StatsNamespace.anomaly: entity {eid!r} has {len(full_vals)} points, "
                        #         f"period={period} needs >= {min_reliable} for a reliable STL fit. Skipping."
                        #     )
                        #     n_dropped += 1
                        #     continue

                        if len(full_vals) < min_required:
                            warnings.warn(
                                f"StatsNamespace.anomaly: entity {eid!r} has {len(full_vals)} points, "
                                f"needs >= {min_required} for period={period}. Skipping."
                            )
                            n_dropped += 1
                            continue

                        try:
                            res = STL(full_vals, period=period).fit()
                            resid = res.resid

                            # Key residuals by the fine-grained time column (date/period).
                            # Keying by year collapses ~26 fortnights into one value.
                            resid_by_time = dict(zip(full_times, resid))
                            base_resid = [
                                r
                                for y, r in zip(full_years, resid)
                                if baseline[0] <= y <= baseline[1]
                            ]
                            std = _sf(pl.Series(base_resid).std(ddof=1)) or 1.0

                            ts_scores = [
                                float(resid_by_time[t] / std)
                                if t in resid_by_time
                                else float("nan")
                                for t in eval_times
                            ]
                            ts_flags = [
                                abs(s) > threshold if s == s else False
                                for s in ts_scores
                            ]  # s==s filters NaN

                        except Exception as e:
                            warnings.warn(
                                f"StatsNamespace.anomaly: STL fit failed for entity {eid!r}: {e}"
                            )
                            ts_scores = [float("nan")] * len(eval_years_lookup)
                            ts_flags = [False] * len(eval_years_lookup)

                    for t, sc, fl in zip(eval_times, ts_scores, ts_flags):
                        rows.append(
                            {
                                key: eid,
                                output_time_col: t,
                                "anomaly_score": float(sc),
                                "is_anomaly": bool(fl),
                            }
                        )

                if rows:
                    data = pl.DataFrame(rows)
                else:
                    data = pl.DataFrame(
                        {
                            key: pl.Series([], dtype=pl.String),
                            output_time_col: pl.Series(
                                [], dtype=pl.Date if date_col else pl.Int32
                            ),
                            "anomaly_score": pl.Series([], dtype=pl.Float64),
                            "is_anomaly": pl.Series([], dtype=pl.Boolean),
                        }
                    )

            if n_dropped > 0:
                if n_kept == 0:
                    raise ValueError(
                        f"StatsNamespace.anomaly: all {n_dropped} entities were dropped "
                        f"because each had fewer than min_obs={effective_min_obs} baseline observations."
                    )
                warnings.warn(
                    f"StatsNamespace.anomaly: dropped {n_dropped} "
                    f"{'entity' if n_dropped == 1 else 'entities'} with fewer than "
                    f"min_obs={effective_min_obs} baseline observations.",
                    UserWarning,
                    stacklevel=2,
                )

            global_base_vals = (
                df.filter(pl.col(year_col).is_between(baseline[0], baseline[1]))[column]
                .drop_nulls()
                .to_numpy()
                .astype(float)
            )
            meta = {
                "mode": "timeseries",
                "method": method.value,
                "baseline": baseline,
                "target_years": target_years,
                "baseline_mean": _sf(pl.Series(global_base_vals).mean())
                if len(global_base_vals) > 0
                else float("nan"),
                "baseline_fitted": True,
                "n_entities_dropped": n_dropped,
            }

        else:
            raise ValueError(
                f"StatsNamespace.anomaly: Unknown mode {mode!r}. Valid options: 'cross_sectional', 'timeseries'."
            )

        return self._r._replace(data=data, has_geometry=False, metadata=meta)

    def similarity(
        self,
        target: str | None = None,
        columns: dict[str, Any] | Sequence[str | pl.Expr] | None = None,
        method: SimilarityMethod = SimilarityMethod.EUCLIDEAN,
        top_n: int = 10,
        *,
        targets: Sequence[str] | None = None,
        match_on: Sequence[str] | None = None,
        candidates: pl.Expr | Sequence[str] | None = None,
        standardise: bool = True,
    ) -> Result:
        """Find the entities most similar to one or more targets across ``columns``.

        Each entity is a feature vector over ``columns`` (time-varying columns
        are averaged per entity).  Distances are computed on z-scored features
        unless ``standardise=False``.  For "find recovered micro-watersheds like
        these 60", combine exact context matching, a candidate pool and
        several targets::

            res.stats.similarity(
                targets=failing_ids,
                columns=["rainfall", "delta_g", "slope"],
                match_on=["aquifer_class", "canal_command"],
                candidates=pl.col("recovered"),
                top_n=3,
            )

        Args:
            target: Key value of a single reference entity.  Gives the
                single-target output layout.  Exactly one of ``target`` and
                ``targets`` is required.
            columns: The features.  Either a list of column names or named
                Polars expressions from ``result.data``, or a mapping
                ``{column_name: None | (resolution, filter_dict)}``:

                * ``None`` — use the column directly from ``result.data``.
                * ``(resolution, filter_dict)`` — fetch from the entity's file at
                  the given resolution (``"static"``, ``"annual"``,
                  ``"sub_annual"``).  Supported ``filter_dict`` keys:

                  - ``"year": int | (int, int)`` — year equality or range.
                  - ``"season": str`` — season label (``"kharif"`` etc.).
                  - ``"agg": str`` — time-aggregation before joining
                    (``"mean"`` default, ``"sum"``, ``"min"``, ``"max"``).

            method: Distance metric. A :class:`~core_lens.base.namespaces.stats.SimilarityMethod` enum value.
            top_n: Number of most-similar entities to return per target (default 10).
            targets: Key values of several reference entities.  Gives the
                multi-target output layout.  Targets with missing features
                are skipped with a warning.
            match_on: Columns of ``result.data`` that a match must equal
                exactly (e.g. aquifer class, canal command).  Each must be
                constant within an entity; entities with a null value never
                match.
            candidates: Restricts the pool of possible matches: a Polars
                expression (an entity qualifies if any of its rows satisfies
                it) or a list of key values.
            standardise: Z-score each feature over all entities before
                computing distances (default ``True``).

        Returns:
            Result: With ``target``: ``key_col | similarity_score | rank``.
            With ``targets``: ``target | match | similarity_score | distance | rank``.
            ``similarity_score`` is ``1 / (1 + distance)``.  A target never
            matches itself; fewer than ``top_n`` rows are returned when fewer
            entities qualify.

        Raises:
            ValueError: If ``method`` is invalid, both or neither of
                ``target`` / ``targets`` are given, no columns can be
                resolved, a ``match_on`` column varies within an entity, or
                the target(s) are not found.
            core_lens.errors.UnknownColumnError: For unknown column names.

        Under the hood:
            - Euclidean, Manhattan, and Cosine distances are computed using optimized NumPy operations.
            - Mahalanobis distance uses ``scipy.spatial.distance.mahalanobis``.

        """
        if columns is None:
            raise ValueError("StatsNamespace.similarity: columns is required.")
        if not isinstance(columns, dict):
            ns, names, exprs = self._with_exprs(list(columns))
            out = ns.similarity(
                target,
                {n: None for n in names},
                method,
                top_n,
                targets=targets,
                match_on=match_on,
                candidates=candidates,
                standardise=standardise,
            )
            return self._record_exprs(out, exprs) if exprs else out

        if (target is None) == (targets is None):
            raise ValueError(
                "StatsNamespace.similarity: pass exactly one of target= (one entity) "
                "or targets= (a list of entities)."
            )
        match_cols = list(match_on or [])
        cand_cols = (
            candidates.meta.root_names() if isinstance(candidates, pl.Expr) else []
        )
        self._check_columns(
            [c for c, spec in columns.items() if spec is None] + match_cols + cand_cols,
            "similarity",
        )
        if not isinstance(method, SimilarityMethod):
            raise ValueError(
                f"StatsNamespace.similarity: method must be a SimilarityMethod. "
                f"Valid options: {[e.name for e in SimilarityMethod]}."
            )

        key = self._r.key_cols[0]
        df = self._collect(
            key,
            *(c for c, spec in columns.items() if spec is None),
            *match_cols,
            *cand_cols,
        )

        # --- Build feature DataFrame ------------------------------------------
        # One row per entity: time-varying result columns are averaged so an
        # annual result does not yield one feature vector per entity-year.
        feat = df.select([key]).unique(maintain_order=True)
        direct = [c for c, spec in columns.items() if spec is None]
        if direct:
            feat = feat.join(
                df.group_by(key, maintain_order=True).agg(
                    [pl.col(c).mean() for c in direct]
                ),
                on=key,
                how="left",
                maintain_order="left",
            )

        for col_name, spec in columns.items():
            if spec is None:
                continue

            # spec = (resolution_str, filter_dict)
            if not (isinstance(spec, tuple) and len(spec) == 2):
                raise ValueError(
                    f"StatsNamespace.similarity: Column spec for {col_name!r} must be "
                    "None or a (resolution, filter_dict) tuple."
                )

            resolution_str, filter_dict = spec
            filter_dict = dict(filter_dict) if filter_dict else {}

            entity = self._r.entity
            path: str | None
            if resolution_str == "static":
                path = entity.static_path
            elif resolution_str == "annual":
                path = entity.annual_path
            elif resolution_str == "sub_annual":
                path = entity.sub_annual_path
            else:
                raise ValueError(
                    f"StatsNamespace.similarity: Unknown resolution {resolution_str!r} "
                    "in column spec. Valid: 'static', 'annual', 'sub_annual'."
                )

            if path is None:
                continue  # entity doesn't have this resolution

            try:
                abs_path = entity._resolve(path)
            except FileNotFoundError:
                continue

            schema = cached_read_schema(abs_path, entity._storage_options)

            check_columns(
                [col_name],
                schema,
                "StatsNamespace.similarity",
                where=f"the {resolution_str} data",
            )

            col_lf = scan_parquet(
                abs_path, storage_options=entity._storage_options or None
            )

            # Apply year filter.
            if "year" in filter_dict:
                yr = filter_dict["year"]
                profile = entity.schema_profile
                yr_col: str | None = None
                if resolution_str == "annual":
                    yr_col = profile.annual_time_col
                elif resolution_str == "sub_annual":
                    yr_col = profile.sub_annual_time_col
                # Fallback: look for a literal "year" integer column.
                if yr_col is None and "year" in schema:
                    yr_col = "year"
                if yr_col is not None:
                    if isinstance(yr, int):
                        col_lf = col_lf.filter(pl.col(yr_col) == yr)
                    else:
                        col_lf = col_lf.filter(pl.col(yr_col).is_between(yr[0], yr[1]))

            # Apply season filter.
            if "season" in filter_dict and "season" in schema:
                col_lf = col_lf.filter(pl.col("season") == filter_dict["season"])

            # Aggregate over time per entity.
            agg_fn = filter_dict.get("agg", "mean")
            if agg_fn == "sum":
                agg_expr = pl.col(col_name).sum().alias(col_name)
            elif agg_fn == "min":
                agg_expr = pl.col(col_name).min().alias(col_name)
            elif agg_fn == "max":
                agg_expr = pl.col(col_name).max().alias(col_name)
            else:  # mean (default)
                agg_expr = pl.col(col_name).mean().alias(col_name)

            if resolution_str == "static":
                # Static: no grouping needed — one row per entity.
                fetched = collect_lf(col_lf.select([key, col_name]))
            else:
                fetched = collect_lf(col_lf.group_by(key).agg(agg_expr))

            feat = feat.join(
                fetched.select([key, col_name]),
                on=key,
                how="left",
                maintain_order="left",
            )

        feature_cols = [c for c in feat.columns if c != key]

        if not feature_cols:
            raise ValueError(
                f"StatsNamespace.similarity: None of the specified columns "
                f"{list(columns)} could be resolved. "
                f"Available columns in result: {self._r.schema.names()}."
            )

        feat = feat.drop_nulls(subset=feature_cols)
        ids = feat[key].to_list()
        pos = {k: i for i, k in enumerate(ids)}

        wanted = [target] if target is not None else list(targets or [])
        found = [t for t in wanted if t in pos]
        skipped = [t for t in wanted if t not in pos]
        if target is not None and skipped:
            raise ValueError(
                f"StatsNamespace.similarity: Target entity {target!r} not found in "
                f"{key} column after resolving columns and dropping null rows."
            )
        if not found:
            raise ValueError(
                f"StatsNamespace.similarity: none of the targets {wanted} were found "
                "with complete features."
            )
        if skipped:
            warnings.warn(
                f"StatsNamespace.similarity: skipped {len(skipped)} target(s) without "
                f"complete features: {skipped[:10]}.",
                UserWarning,
                stacklevel=2,
            )

        allowed = np.ones(len(ids), dtype=bool)
        if candidates is not None:
            if isinstance(candidates, pl.Expr):
                cand_keys = set(df.filter(candidates)[key].to_list())
            else:
                cand_keys = set(candidates)
            allowed &= np.array([k in cand_keys for k in ids], dtype=bool)

        match_vals: list[np.ndarray] = []
        if match_cols:
            per_entity = df.group_by(key).agg(
                [pl.col(c).n_unique().alias(f"__n_{c}") for c in match_cols]
                + [pl.col(c).drop_nulls().first() for c in match_cols]
            )
            varying = [c for c in match_cols if (per_entity[f"__n_{c}"] > 1).any()]
            if varying:
                raise ValueError(
                    f"StatsNamespace.similarity: match_on column(s) {varying} vary "
                    "within an entity; use static columns (with_static) or filter "
                    "to one period first."
                )
            aligned = feat.select(key).join(
                per_entity.select([key, *match_cols]),
                on=key,
                how="left",
                maintain_order="left",
            )
            match_vals = [aligned[c].to_numpy() for c in match_cols]

        mat = feat.select(feature_cols).to_numpy().astype(float)
        if standardise:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                means = np.nanmean(mat, axis=0)
                stds = np.nanstd(mat, axis=0, ddof=1)
            stds[np.isnan(stds) | (stds == 0)] = 1.0
            norm = (mat - means) / stds
        else:
            norm = mat

        metric = method
        vi: np.ndarray | None = None
        if method is SimilarityMethod.MAHALANOBIS:
            try:
                vi = np.linalg.pinv(np.atleast_2d(np.cov(norm.T)))
            except Exception as exc:
                warnings.warn(
                    "StatsNamespace.similarity: could not invert the covariance "
                    f"matrix ({exc}); using Euclidean distance instead.",
                    UserWarning,
                    stacklevel=2,
                )
                metric = SimilarityMethod.EUCLIDEAN

        def _distances(tvec: np.ndarray) -> np.ndarray:
            if metric is SimilarityMethod.EUCLIDEAN:
                return np.asarray(np.sqrt(np.sum((norm - tvec) ** 2, axis=1)))
            if metric is SimilarityMethod.MANHATTAN:
                return np.asarray(np.sum(np.abs(norm - tvec), axis=1))
            if metric is SimilarityMethod.COSINE:
                row_norms = np.linalg.norm(norm, axis=1)
                row_norms[row_norms == 0] = 1.0
                tnorm = np.linalg.norm(tvec) or 1.0
                return np.asarray(1.0 - (norm @ tvec) / (row_norms * tnorm))
            assert vi is not None
            diff = norm - tvec
            return np.asarray(
                np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff, vi, diff), 0.0))
            )

        rows: list[dict[str, Any]] = []
        for t in found:
            tidx = pos[t]
            dists = _distances(norm[tidx]).astype(float)
            ok = allowed.copy()
            ok[tidx] = False
            for vals in match_vals:
                tv = vals[tidx]
                if tv is None or (isinstance(tv, float) and np.isnan(tv)):
                    ok[:] = False
                else:
                    ok &= np.array([v == tv for v in vals], dtype=bool)
            dists[~ok] = np.inf
            order = [
                i for i in np.argsort(dists, kind="stable") if np.isfinite(dists[i])
            ]
            for rank, i in enumerate(order[:top_n], start=1):
                rows.append(
                    {
                        "target": t,
                        "match": ids[i],
                        "similarity_score": float(1.0 / (1.0 + dists[i])),
                        "distance": float(dists[i]),
                        "rank": rank,
                    }
                )

        key_dtype = df.schema[key]
        data = pl.DataFrame(
            rows,
            schema={
                "target": key_dtype,
                "match": key_dtype,
                "similarity_score": pl.Float64,
                "distance": pl.Float64,
                "rank": pl.Int64,
            },
        )
        if target is not None:
            data = data.select(pl.col("match").alias(key), "similarity_score", "rank")

        metadata: dict[str, Any] = {
            "method": method.value,
            "target": target,
            "targets": found if targets is not None else None,
            "targets_skipped": skipped,
            "columns": {k: v for k, v in columns.items()},
            "top_n": top_n,
            "match_on": match_cols,
            "candidates": (
                str(candidates)
                if isinstance(candidates, pl.Expr)
                else (len(list(candidates)) if candidates is not None else None)
            ),
            "standardise": standardise,
            "mahalanobis_fallback": metric is not method,
        }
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
