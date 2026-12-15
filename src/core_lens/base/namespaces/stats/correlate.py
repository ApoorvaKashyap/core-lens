"""Correlation, including partial correlation: ``result.stats.correlate``."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any, Sequence, cast

import numpy as np
import polars as pl

from core_lens.base.namespaces.stats._common import _StatsBase, _coerce_method
from core_lens.base.namespaces.stats.enums import (
    CorrelateMethod,
    CorrelationError,
)
from core_lens.utils.optional import requires

if TYPE_CHECKING:
    from core_lens.base.result import Result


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


class CorrelateMixin(_StatsBase):
    """Pooled and per-entity correlation."""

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
        method = _coerce_method(method, CorrelateMethod)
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
