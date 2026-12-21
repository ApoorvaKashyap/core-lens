# Statistical Analysis

```{tip}
Wherever a stats method takes a column (`describe`, `correlate` including `controls`, `test`, `change`, `anomaly`), you can pass a named Polars expression instead, such as `(pl.col("delta_g") / pl.col("rainfall")).alias("storage_per_rain")`. It is computed as a derived column first, and `result.metadata["expressions"]` records what each name stands for. An unnamed expression other than a bare `pl.col("x")` must be given a new name with `.alias(...)`.
```

The `result.stats` namespace provides analytical tools for geospatial and time-series data. All statistical methods return a new `Result` object with the computed values in `.data` (materialise via `.df()`) and method parameters or test summaries in `.metadata`.

## Descriptive Statistics

```python
# Describe specific columns (one row per column)
desc = res.stats.describe(columns=["ndvi", "rainfall"])
print(desc.df())

# Breakdown per entity (mean and std per entity key)
desc_entity = res.stats.describe(columns=["ndvi", "rainfall"], by="entity")
```

## Correlation

Compute pooled or per-entity correlations between variables. `min_obs` sets the minimum number of non-null observations required overall (pooled) or per group (`group_by` mode; default `3`); groups below `min_obs` are skipped:

```python
from core_lens.base.namespaces.stats import CorrelateMethod

# Pooled correlation across all rows
corr = res.stats.correlate(
    columns=["ndvi", "rainfall", "temperature"],
    method=CorrelateMethod.PEARSON,  # or SPEARMAN, KENDALL
    across="entity",  # metadata axis label: "entity" or "time"
)

# Per-entity time-series correlation (one row per entity)
corr_per_entity = res.stats.correlate(
    columns=["ndvi", "rainfall"],
    method=CorrelateMethod.SPEARMAN,
    across="time",
    group_by="mws_id",
    min_obs=3,
)
```

### Partial correlation

Pass `controls` to remove the effect of other variables, for example the other causes of the same target. Each column of a pair is regressed on the controls and the residuals are correlated (on ranks for `SPEARMAN`). The p-value uses `n - 2 - len(controls)` degrees of freedom, and at least `len(controls) + 3` complete rows are needed. `KENDALL` is not supported with controls.

```python
# Pooled: adds n_obs (complete rows used); metadata["controls"] records the controls
partial = res.stats.correlate(
    columns=["rainfall", "ndvi"],
    controls=["irrigated_area", "temperature"],
)

# Per entity, on ranks
partial_per_entity = res.stats.correlate(
    columns=["rainfall", "ndvi"],
    method=CorrelateMethod.SPEARMAN,
    group_by="mws_id",
    controls=["temperature"],
    min_obs=6,
)
```

## Hypothesis Testing

Test for significant differences between groups, time periods, or against a single-sample reference value:

```python
from core_lens.base.namespaces.stats import TestMethod

# Group-based testing
test_res = res.stats.test(
    column="cropping_intensity",
    groups="temperature_zone",
    method=TestMethod.MANN_WHITNEY,
)
print(test_res.metadata["p_value"], test_res.metadata["significant"])

# Period-based testing (uses the integer `year` column on annual or sub-annual results; raises ValueError if absent, e.g. on static results)
test_period = res.stats.test(
    column="ndvi",
    periods=[(2010, 2015), (2016, 2023)],
    method=TestMethod.T_TEST,
)

# Single-sample test against a reference value (T_TEST or WILCOXON)
test_ref = res.stats.test(
    column="ndvi",
    against=0.5,
    method=TestMethod.T_TEST,
)
```

If `method` is omitted, each sample is checked for normality on its own (Shapiro-Wilk, 0.05):

| Mode | All samples normal | Otherwise |
| :--- | :--- | :--- |
| `against=` | `T_TEST` | `WILCOXON` |
| two groups or periods | `T_TEST` | `MANN_WHITNEY` |
| more than two | `KRUSKAL` | `KRUSKAL` |

Comparisons of more than two groups or periods always run Kruskal-Wallis. Passing a two-sample method there raises a `UserWarning`, and Kruskal-Wallis runs instead. `metadata["method"]` always names the test that ran, and `metadata["method_auto_selected"]` says whether it was chosen automatically.

## Change Detection

Analyse absolute, percentage, or linear trend changes between two years. `method` defaults to `ChangeMethod.ABSOLUTE`. For absolute and percentage change, each of `from_period` and `to_period` can also be an inclusive `(start, end)` period, compared by the entity's mean over it; trend takes single years only. Values are first averaged to one row per entity per year (per entity, season and year when a `season` column is present, for absolute and percentage), so sub-annual results compare yearly means; `metadata["aggregated_to_year"]` records whether any averaging happened:

```python
from core_lens.base.namespaces.stats import ChangeMethod

# Linear trend over time (slope, r_squared, direction)
trend = res.stats.change(
    column="ndvi", from_period=2010, to_period=2023, method=ChangeMethod.TREND
)

# Absolute (default) or percentage change between two single years
abs_change = res.stats.change(
    column="tree_cover",
    from_period=2018,
    to_period=2023,
)
pct_change = res.stats.change(
    column="tree_cover",
    from_period=2018,
    to_period=2023,
    method=ChangeMethod.PERCENTAGE,
)

# This year against a multi-year baseline (mean over 2015-2020 per entity).
# Output has period_from / period_to ("2015-2020", "2023") and n_from / n_to
# (years with data in each period) instead of year_from / year_to.
vs_baseline = res.stats.change(column="ndvi", from_period=(2015, 2020), to_period=2023)
```

## Anomaly Detection

Identify anomalies against a historical baseline or cross-sectionally:

```python
from core_lens.base.namespaces.stats import AnomalyCrossMethod, AnomalyTsMethod

# Timeseries anomaly against its own history (baseline and target_years must be disjoint)
# min_obs defaults to 8 for MAD/CUSUM and 24 for STL; pass e.g. min_obs=5 for short annual series
ts_anomalies = res.stats.anomaly(
    column="ndvi",
    mode="timeseries",
    method=AnomalyTsMethod.STL,  # or CUSUM, MAD
    baseline=(2010, 2018),
    target_years=(2019, 2023),
    threshold=2.0,
)

# Cross-sectional anomaly against other entities
cross_anomalies = res.stats.anomaly(
    column="ndvi",
    mode="cross_sectional",
    method=AnomalyCrossMethod.ZSCORE,  # or IQR, PERCENTILE, THRESHOLD
    baseline=(2010, 2020),
)
```

## Similarity Search

Find entities most similar to a target entity across static and/or temporal columns:

```python
from core_lens.base.namespaces.stats import SimilarityMethod

similar = res.stats.similarity(
    target="13_551",
    columns={
        "area_in_ha": None,  # read directly from current Result
        "rainfall": ("annual", {"year": 2018}),
        "ndvi": ("sub_annual", {"season": "kharif", "year": 2020, "agg": "mean"}),
    },
    method=SimilarityMethod.EUCLIDEAN,  # or COSINE, MAHALANOBIS, MANHATTAN
    top_n=10,
)
```

`columns` may also be a plain list of column names or Polars expressions;
rows are averaged per entity, so an annual result works directly.

### Matched controls for several targets

Pass `targets=` to find matches for many entities in one call. The output is
long: `target | match | similarity_score | distance | rank`, with up to
`top_n` matches per target. A target never matches itself.

```python
controls = res.stats.similarity(
    targets=treated_ids,
    columns=["rainfall", "ndvi"],
    match_on=["aquifer_class"],       # matches must share these values exactly
    candidates=~pl.col("treated"),    # or a list of keys
    standardise=True,                 # z-score features (default)
    top_n=3,
)
```

- `match_on` columns must be constant within an entity; otherwise a
  `ValueError` is raised.
- `candidates` restricts the pool: an entity qualifies if any of its rows
  satisfies the expression, or if its key is in the list.
- Targets missing from the result are skipped with a warning and listed in
  `metadata["targets_skipped"]`; if none are found, a `ValueError` is raised.
- If the Mahalanobis covariance matrix is singular, Euclidean distance is used
  with a warning, and `metadata["mahalanobis_fallback"]` is `True`.
