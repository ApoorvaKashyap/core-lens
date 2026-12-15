"""Anomaly detection: ``result.stats.anomaly``."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from core_lens.base.namespaces.stats._common import _StatsBase, _coerce_method, _sf
from core_lens.base.namespaces.stats.enums import (
    AnomalyCrossMethod,
    AnomalyTsMethod,
)
from core_lens.utils.optional import requires

if TYPE_CHECKING:
    from core_lens.base.result import Result


_MIN_OBS: dict[str, int] = {
    "stl": 24,
    "cusum": 8,
    "mad": 8,
    "zscore": 8,
    "iqr": 8,
    "percentile": 8,
    "threshold": 8,
}

# The least STL can fit: the period falls to 2 for short series and STL
# needs two full periods.
_STL_MIN_POINTS = 4


class AnomalyMixin(_StatsBase):
    """Cross-sectional and time-series anomalies."""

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
            method = _coerce_method(method, AnomalyCrossMethod)
            if not isinstance(method, AnomalyCrossMethod):
                raise ValueError(
                    f"StatsNamespace.anomaly: mode 'cross_sectional' does not support method {method!r}. "
                    f"Valid options: {[e.name for e in AnomalyCrossMethod]}."
                )
            data, meta = _cross_sectional(
                df, key, column, method, baseline, target_years, threshold, min_obs
            )
        elif mode == "timeseries":
            method = _coerce_method(method, AnomalyTsMethod)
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
            data, meta = _timeseries(
                df,
                key,
                column,
                year_col,
                method,
                baseline,
                target_years,
                threshold,
                min_obs,
            )
        else:
            raise ValueError(
                f"StatsNamespace.anomaly: Unknown mode {mode!r}. Valid options: 'cross_sectional', 'timeseries'."
            )

        return self._r._replace(data=data, has_geometry=False, metadata=meta)


def _values(df: pl.DataFrame, column: str) -> np.ndarray:
    """Non-null values of ``column`` as a float array."""
    return df[column].drop_nulls().to_numpy().astype(float)


def _in_years(df: pl.DataFrame, year_col: str, years: tuple[int, int]) -> pl.DataFrame:
    """Rows whose ``year_col`` lies in the inclusive ``years`` window."""
    return df.filter(pl.col(year_col).is_between(years[0], years[1]))


def _target_rows(
    df: pl.DataFrame,
    year_col: str,
    baseline: tuple[int, int],
    target_years: tuple[int, int] | None,
) -> pl.DataFrame:
    """Rows to score: ``target_years`` if given, else everything after the baseline."""
    if target_years is None:
        return df.filter(pl.col(year_col) > baseline[1])
    return _in_years(df, year_col, target_years)


def _cross_sectional(
    df: pl.DataFrame,
    key: str,
    column: str,
    method: AnomalyCrossMethod,
    baseline: tuple[int, int] | None,
    target_years: tuple[int, int] | None,
    threshold: float,
    min_obs: int | None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score every row against the pooled reference distribution.

    Args:
        df (pl.DataFrame): Collected data with ``key``, ``column`` and maybe ``year``.
        key (str): Entity key column.
        column (str): Value column.
        method (AnomalyCrossMethod): Scoring method.
        baseline (tuple[int, int] | None): Reference years; all rows if None or no ``year``.
        target_years (tuple[int, int] | None): Years to score; all rows if None.
        threshold (float): Flag threshold for ZSCORE and THRESHOLD.
        min_obs (int | None): Minimum reference observations; method default if None.

    Returns:
        tuple[pl.DataFrame, dict[str, Any]]: ``key | anomaly_score | is_anomaly`` and metadata.

    Raises:
        ValueError: If the reference has fewer than ``min_obs`` observations.
    """
    has_year = "year" in df.columns
    ref_df = _in_years(df, "year", baseline) if baseline and has_year else df
    ref_vals = _values(ref_df, column)

    effective_min_obs = min_obs if min_obs is not None else _MIN_OBS[method.value]
    if len(ref_vals) < effective_min_obs:
        raise ValueError(
            f"StatsNamespace.anomaly: method {method!r} requires at least {effective_min_obs} baseline observations, "
            f"but only got {len(ref_vals)}."
        )

    eval_df = _in_years(df, "year", target_years) if target_years and has_year else df
    all_vals = eval_df[column].to_numpy().astype(float)
    scores, flags, stats = _CROSS_SCORERS[method](ref_vals, all_vals, threshold)

    data = eval_df.select(pl.col(key)).with_columns(
        pl.Series("anomaly_score", scores, dtype=pl.Float64),
        pl.Series("is_anomaly", flags, dtype=pl.Boolean),
    )
    meta: dict[str, Any] = {
        "mode": "cross_sectional",
        "method": method.value,
        "baseline": baseline,
        "target_years": target_years,
        **stats,
    }
    return data, meta


_Scored = tuple[np.ndarray, np.ndarray, dict[str, Any]]


def _zscore(ref: np.ndarray, vals: np.ndarray, threshold: float) -> _Scored:
    """Standard score against the reference mean and sample std."""
    rs = pl.Series(ref)
    mean, std = _sf(rs.mean()), _sf(rs.std(ddof=1))
    scores = (vals - mean) / (std or 1.0)
    return (
        scores,
        np.abs(scores) > threshold,
        {"baseline_mean": mean, "baseline_std": std},
    )


def _iqr(ref: np.ndarray, vals: np.ndarray, threshold: float) -> _Scored:
    """Tukey fences: flagged outside ``[q1 - 1.5 IQR, q3 + 1.5 IQR]``."""
    rs = pl.Series(ref)
    q1, q3 = _sf(rs.quantile(0.25)), _sf(rs.quantile(0.75))
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    scores = (vals - _sf(rs.median())) / (iqr or 1.0)
    stats = {"baseline_mean": _sf(rs.mean()), "q1": q1, "q3": q3, "iqr": iqr}
    return scores, (vals < lo) | (vals > hi), stats


def _percentile(ref: np.ndarray, vals: np.ndarray, threshold: float) -> _Scored:
    """Flagged outside the reference 5th to 95th percentile band."""
    rs = pl.Series(ref)
    lo, hi = _sf(rs.quantile(0.05)), _sf(rs.quantile(0.95))
    scores = (vals - _sf(rs.median())) / (_sf(rs.std()) or 1.0)
    stats = {"baseline_mean": _sf(rs.mean()), "lower_pct": lo, "upper_pct": hi}
    return scores, (vals < lo) | (vals > hi), stats


def _absolute(ref: np.ndarray, vals: np.ndarray, threshold: float) -> _Scored:
    """Raw deviation from the reference mean, flagged beyond ``threshold``."""
    mean = _sf(pl.Series(ref).mean())
    scores = vals - mean
    stats = {"baseline_mean": mean, "threshold": threshold}
    return scores, np.abs(scores) > threshold, stats


_CROSS_SCORERS = {
    AnomalyCrossMethod.ZSCORE: _zscore,
    AnomalyCrossMethod.IQR: _iqr,
    AnomalyCrossMethod.PERCENTILE: _percentile,
    AnomalyCrossMethod.THRESHOLD: _absolute,
}


def _timeseries(
    df: pl.DataFrame,
    key: str,
    column: str,
    year_col: str,
    method: AnomalyTsMethod,
    baseline: tuple[int, int],
    target_years: tuple[int, int] | None,
    threshold: float,
    min_obs: int | None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score each entity's target period against its own baseline.

    Args:
        df (pl.DataFrame): Collected data with ``key``, ``column`` and ``year_col``.
        key (str): Entity key column.
        column (str): Value column.
        year_col (str): Column that drives baseline and target windows.
        method (AnomalyTsMethod): Scoring method.
        baseline (tuple[int, int]): Reference years, inclusive.
        target_years (tuple[int, int] | None): Years to score; after baseline if None.
        threshold (float): Flag threshold.
        min_obs (int | None): Minimum baseline observations per entity.

    Returns:
        tuple[pl.DataFrame, dict[str, Any]]: ``key | <time_col> | anomaly_score |
        is_anomaly`` and metadata.

    Raises:
        ValueError: If every entity is dropped, for too few baseline observations
            or a series too short for STL.
    """
    # Finer-grained time column for sub-annual data, if present; `year_col`
    # still drives baseline/target windowing.
    date_col = next(
        (c for c in ("date", "period", "period_start") if c in df.columns), None
    )
    time_col = date_col or year_col
    effective_min_obs = min_obs if min_obs is not None else _MIN_OBS[method.value]

    if method is AnomalyTsMethod.MAD:
        data, n_kept, drops = _ts_mad(
            df,
            key,
            column,
            year_col,
            time_col,
            baseline,
            target_years,
            threshold,
            effective_min_obs,
        )
    else:
        data, n_kept, drops = _ts_sequential(
            df,
            key,
            column,
            year_col,
            time_col,
            method,
            baseline,
            target_years,
            threshold,
            effective_min_obs,
        )
        if data.is_empty():
            data = pl.DataFrame(
                {
                    key: pl.Series([], dtype=pl.String),
                    time_col: pl.Series([], dtype=pl.Date if date_col else pl.Int32),
                    "anomaly_score": pl.Series([], dtype=pl.Float64),
                    "is_anomaly": pl.Series([], dtype=pl.Boolean),
                }
            )

    n_dropped = sum(drops.values())
    if n_dropped > 0:
        reasons = {
            "baseline": f"fewer than min_obs={effective_min_obs} baseline observations",
            "short_series": f"fewer than {_STL_MIN_POINTS} non-null observations, "
            "too few for an STL fit",
        }
        detail = "; ".join(f"{n} with {reasons[r]}" for r, n in drops.items() if n)
        if n_kept == 0:
            raise ValueError(
                f"StatsNamespace.anomaly: all {n_dropped} entities were dropped: {detail}."
            )
        warnings.warn(
            f"StatsNamespace.anomaly: dropped {n_dropped} "
            f"{'entity' if n_dropped == 1 else 'entities'}: {detail}.",
            UserWarning,
            stacklevel=3,
        )

    global_base = _values(_in_years(df, year_col, baseline), column)
    meta: dict[str, Any] = {
        "mode": "timeseries",
        "method": method.value,
        "baseline": baseline,
        "target_years": target_years,
        "baseline_mean": _sf(pl.Series(global_base).mean())
        if len(global_base) > 0
        else float("nan"),
        "baseline_fitted": True,
        "n_entities_dropped": n_dropped,
    }
    return data, meta


def _ts_mad(
    df: pl.DataFrame,
    key: str,
    column: str,
    year_col: str,
    time_col: str,
    baseline: tuple[int, int],
    target_years: tuple[int, int] | None,
    threshold: float,
    min_obs: int,
) -> tuple[pl.DataFrame, int, dict[str, int]]:
    """Robust z-score from each entity's baseline median and scaled MAD, vectorised.

    Returns:
        tuple[pl.DataFrame, int, dict[str, int]]: Scored rows, entities kept, and
        entities dropped by reason.
    """
    base_df = _in_years(df, year_col, baseline)
    counts = base_df.group_by(key).agg(pl.col(column).drop_nulls().len().alias("_n"))
    valid_keys = counts.filter(pl.col("_n") >= min_obs).select(key)
    n_kept = valid_keys.height

    base_df = base_df.join(valid_keys, on=key, maintain_order="left")
    med_df = base_df.group_by(key).agg(pl.col(column).median().alias("_med"))
    mad_df = (
        base_df.join(med_df, on=key, maintain_order="left")
        .with_columns((pl.col(column) - pl.col("_med")).abs().alias("_absdev"))
        .group_by(key)
        .agg(pl.col("_absdev").median().alias("_mad"))
    )
    stats_df = med_df.join(mad_df, on=key, maintain_order="left").with_columns(
        (pl.col("_mad") * 1.4826).clip(lower_bound=1e-12).alias("_scale")
    )

    data = (
        _target_rows(df, year_col, baseline, target_years)
        .join(stats_df, on=key, how="inner", maintain_order="left")
        .with_columns(
            ((pl.col(column) - pl.col("_med")) / pl.col("_scale")).alias(
                "anomaly_score"
            )
        )
        .with_columns((pl.col("anomaly_score").abs() > threshold).alias("is_anomaly"))
        .select(key, time_col, "anomaly_score", "is_anomaly")
        .drop_nulls("anomaly_score")
    )
    return data, n_kept, {"baseline": counts.height - n_kept}


def _ts_sequential(
    df: pl.DataFrame,
    key: str,
    column: str,
    year_col: str,
    time_col: str,
    method: AnomalyTsMethod,
    baseline: tuple[int, int],
    target_years: tuple[int, int] | None,
    threshold: float,
    min_obs: int,
) -> tuple[pl.DataFrame, int, dict[str, int]]:
    """Per-entity scoring for the order-dependent methods, CUSUM and STL.

    Returns:
        tuple[pl.DataFrame, int, dict[str, int]]: Scored rows (empty frame if none),
        entities kept, and entities dropped by reason: ``"baseline"`` (too few
        baseline observations) or ``"short_series"`` (too short for STL).
    """
    if method is AnomalyTsMethod.STL:
        # Imported once here: inside the per-entity try a missing package
        # would only show up as a warning per entity.
        with requires("stats"):
            from statsmodels.tsa.seasonal import STL  # type: ignore[import-untyped]

    rows: list[dict[str, Any]] = []
    n_kept = 0
    drops = {"baseline": 0, "short_series": 0}
    sort_cols = list(dict.fromkeys([year_col, time_col]))
    for sub in df.sort(sort_cols).partition_by(key, maintain_order=True):
        eid = sub[key][0]
        base_vals = _values(_in_years(sub, year_col, baseline), column)
        if len(base_vals) < min_obs:
            drops["baseline"] += 1
            continue

        eval_sub = _target_rows(sub, year_col, baseline, target_years).filter(
            pl.col(column).is_not_null()
        )
        eval_times = eval_sub[time_col].to_list()

        scored: list[tuple[float, bool]] | None
        if method is AnomalyTsMethod.CUSUM:
            scored = _cusum(
                base_vals, eval_sub[column].to_numpy().astype(float), threshold
            )
        else:
            scored = _stl(
                STL,
                sub,
                eid,
                column,
                year_col,
                time_col,
                baseline,
                eval_times,
                threshold,
            )
            if scored is None:
                drops["short_series"] += 1
                continue
        n_kept += 1

        for t, (sc, fl) in zip(eval_times, scored):
            rows.append(
                {
                    key: eid,
                    time_col: t,
                    "anomaly_score": float(sc),
                    "is_anomaly": bool(fl),
                }
            )
    return pl.DataFrame(rows), n_kept, drops


def _cusum(
    base_vals: np.ndarray, eval_vals: np.ndarray, threshold: float
) -> list[tuple[float, bool]]:
    """Two-sided tabular CUSUM with slack ``0.5 sd`` and decision limit ``threshold sd``.

    Returns:
        list[tuple[float, bool]]: ``(score, is_anomaly)`` per evaluated value.
    """
    mean = _sf(pl.Series(base_vals).mean())
    std = _sf(pl.Series(base_vals).std(ddof=1)) or 1.0
    k, h = 0.5 * std, threshold * std
    cp = cn = 0.0
    out: list[tuple[float, bool]] = []
    for v in eval_vals:
        cp = max(0.0, cp + v - mean - k)
        cn = max(0.0, cn - v + mean - k)
        s = max(cp, cn)
        out.append((s, s > h))
    return out


def _stl(
    stl_cls: Any,
    sub: pl.DataFrame,
    eid: Any,
    column: str,
    year_col: str,
    time_col: str,
    baseline: tuple[int, int],
    eval_times: list[Any],
    threshold: float,
) -> list[tuple[float, bool]] | None:
    """STL remainder scaled by its baseline spread, for one entity.

    Returns:
        list[tuple[float, bool]] | None: ``(score, is_anomaly)`` per evaluated time,
        NaN scores if the fit fails, or None if the series is too short to fit.
    """
    full = sub.filter(pl.col(column).is_not_null())
    full_vals = full[column].to_numpy().astype(float)
    if len(full_vals) < _STL_MIN_POINTS:
        return None
    period = 26 if len(full_vals) >= 52 else len(full_vals) // 2

    try:
        resid = stl_cls(full_vals, period=period).fit().resid
    except Exception as e:
        warnings.warn(f"StatsNamespace.anomaly: STL fit failed for entity {eid!r}: {e}")
        return [(float("nan"), False)] * len(eval_times)

    # Keyed by the fine time column: keying by year would collapse ~26
    # fortnights into one value.
    resid_by_time = dict(zip(full[time_col].to_list(), resid))
    base_resid = [
        r
        for y, r in zip(full[year_col].to_list(), resid)
        if baseline[0] <= y <= baseline[1]
    ]
    std = _sf(pl.Series(base_resid).std(ddof=1)) or 1.0
    out: list[tuple[float, bool]] = []
    for t in eval_times:
        s = float(resid_by_time[t] / std) if t in resid_by_time else float("nan")
        out.append((s, not np.isnan(s) and abs(s) > threshold))
    return out
