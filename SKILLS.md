---
name: core-lens
description: >
  A Python library for querying, analysing, and visualising geospatial Earth science data.
  Provides a unified interface over microwatersheds (MWS), administrative boundaries, and pluggable domain entities.
  Use this skill to understand how to interact with AoI (Area of Interest), Views, Results, and Statistical analysis.
---

# Agent Instructions: Core-Lens Library

You are an AI Agent tasked with writing or debugging code using the `core-lens` library. `core-lens` is a high-performance Python library designed for querying, filtering, and manipulating large-scale geospatial datasets using deferred execution with **Polars**.

**Read these instructions carefully before writing any code.**

## 1. Core Architectural Constraints

- **Area of Interest (AoI) is the Primary Entry Point**: Never load parquet files directly. Always create an `AoI` object to define the geographical scope and directory context.
- **Lazy Evaluation**: `core-lens` is lazy by default. Accessing an entity like `aoi.mws` creates a `View`. No data is loaded into memory until you call a materialisation method (`.static`, `.annual`, or `.sub_annual`).
- **Polars Over Pandas**: `core-lens` uses Polars for zero-copy operations. Only convert to GeoPandas (`.gdf()`) when strictly necessary for heavy geometric processing.
- **Separation of Concerns**:
  - `AoI`: Filters boundaries, resolves geography, scopes entities, and handles time constraints.
  - `View`: A lazy selection of one entity. Handles filtering (`where`, `spatial_filter`, `between`) and spatial joins.
  - `Result`: Produced by materializing a view. Handles all computation, aggregations, stats, and plotting.
  - `Export`: Separate namespace (`from core_lens.export import geoparquet`).

## 1.5 Logging and Tracing

`core_lens` uses Loguru and is disabled by default. If you need to debug spatial resolution issues or trace validation errors, enable the internal logger:

```python
import sys
from loguru import logger

logger.enable("core_lens")
logger.add(sys.stdout, level="DEBUG")
```

## 2. Initialization and Setup

Before querying, you MUST register the specific entities you plan to use.

```python
from core_lens import AoI, SeasonConfig
from core_lens.entities import MWSEntity, TehsilEntity, WaterbodyEntity

# 1. Register entities FIRST
AoI.register(MWSEntity)
AoI.register(TehsilEntity)
AoI.register(WaterbodyEntity)

# 2. Scoping the AoI (Choose ONE mode)
DATA_ROOT = "data/"
# Mode A: By Administrative Hierarchy
aoi = AoI(DATA_ROOT, tehsil="Pangi", district="Chamba")
# Mode B: By Bounding Box
aoi = AoI(DATA_ROOT, bbox=(76.0, 31.0, 78.0, 33.0))
# Mode C: By specific Entity ID
aoi = AoI(DATA_ROOT, mws_id="13_551")
# By basin (maps to the data's basin column, e.g. ba_name)
aoi = AoI(DATA_ROOT, basin="Krishna")

# List the places a data root covers BEFORE naming one (state | district | tehsil | ba_name | n_mws)
AoI.places(DATA_ROOT)
# Place names are matched leniently ("nasik" -> "Nashik", with a UserWarning);
# unknown names raise PlaceNotFoundError listing the closest names. Pass names as
# separate keyword arguments (state=..., district=...), never as a tuple.

# How a named AoI selects each entity: "attribute" (default: match the place columns),
# "centroid" (centroid inside the boundary polygon) or "area" (at least half inside).
# Here MWS are selected by attribute and waterbodies by polygon.
aoi = AoI(DATA_ROOT, tehsil="Pangi", scope={"waterbody": "centroid"})
# scope="centroid" applies to every entity. Only valid with named places: bbox= and
# geometry= AoIs always scope by polygon.

# Optional: Override default seasons (kharif, rabi, zaid)
custom_seasons = SeasonConfig(
    kharif=("06-01", "10-15"), rabi=("10-16", "02-28"), zaid=("03-01", "05-31")
)
aoi_custom = AoI(DATA_ROOT, tehsil="Pangi", seasons=custom_seasons)

# Optional: reuse schema, boundary and place lookups across runs of the same script.
# Off by default; or set CORE_LENS_PERSISTENT_CACHE=1 (and CORE_LENS_DATA_VERSION=<tag>).
import core_lens

core_lens.configure_cache()  # keyed on data file fingerprints
core_lens.configure_cache(data_version="2025.2")  # or on a dataset release tag
```

## 3. Querying & Filtering (Views)

Entities on the `AoI` object are accessed as **Views**. Views are lazy and can be chained.

```python
# Access the view
mws_view = aoi.mws

# Attribute Filtering (supports exact match, lists, and automatically casts to match column dtype)
filtered = mws_view.where(state="Himachal Pradesh")
# Place values are matched leniently ("nasik" -> "Nashik", with a UserWarning); basin= maps to ba_name.
# Unknown columns raise UnknownColumnError and unknown places PlaceNotFoundError, both listing close matches.
# where() reads no entity rows: if nothing matches, the UserWarning comes when the result's data is collected.

# Spatial Filtering (inside the AoI)
spatial_filtered = mws_view.spatial_filter(bbox=(76.5, 31.5, 77.5, 32.5))

# Temporal Filtering
# Note: You can filter by exact years, a range of years, or predefined seasons.
from core_lens.base.view import Season

# Calendar years (Jan-Dec), inclusive; use for annual data. `year=` is ONLY valid together with `season=`.
years_view = mws_view.between(years=(2015, 2021))
temporal_view = mws_view.between(year=(2020, 2022), season=Season.KHARIF)
current_view = mws_view.between(season=Season.CURRENT)
```

## 4. Materialization (Loading Data)

You must materialize the view into a `Result` to perform computations.
Choose the resolution based on what you need:
- `.static`: One row per entity, includes `geometry`.
- `.annual`: Time-series, aggregated annually. (NO geometry by default).
- `.sub_annual`: High-frequency time-series. (NO geometry by default).

```python
static_result = filtered.static.materialise()
annual_result = years_view.annual.materialise()
```
`.static`, `.annual` and `.sub_annual` already return a lazy `Result`. `.materialise()` is optional: it caches the data in memory, which helps when you use the same result several times.

```python
# To access underlying data structures:
df = static_result.df()  # Polars DataFrame (Zero-copy)
lazy_df = static_result.lazy()  # Polars LazyFrame
gdf = static_result.gdf()  # GeoPandas GeoDataFrame (Heavy!)
```

## 5. Computation and Data Manipulation (Result API)

All data manipulation happens on the `Result` object.

```python
import polars as pl

# Derive new columns
res = annual_result.derive("water_shortage", pl.col("rainfall") - pl.col("storage"))

# Aggregation. Supported `by` values:
#   None   -> one row per entity (all time periods collapsed)
#   "all"  -> one row for the whole AoI (no key columns; also valid on static)
#   "year" -> one row per entity per year (annual or sub_annual)
#   "all_year" -> one row per year for the whole AoI, entities pooled (annual or sub_annual)
#   "month", "year_month", "season", "season_year" -> sub_annual only
agg_res = res.aggregate(pl.mean("ndvi").alias("avg_ndvi"), by="year")

# Static columns (area, aquifer class, ...) on a time series: no manual join needed.
# Names other than area_in_ha are illustrative; check the static schema.
res = annual_result.with_static(["area_in_ha", "aquifer_class"])

# Filter and join without leaving the Result API (stats/plot keep working)
dry = res.filter(pl.col("rainfall") < 500, year=2022)
both = res.join(other_res)  # on key columns (+ year when both have it)
# from core_lens.base.result import Result
wrapped = Result.from_frame(my_polars_df, like=res)

# res.df() and res.collect() both return a pl.DataFrame; res.schema is a property (no parentheses)

# Reattaching Geometry
# Time-series results drop geometry to save memory. Reattach it if you need to map them:
geo_result = agg_res.with_geometry()
```

## 6. Spatial Joins

Spatial joins are lazy and enrich a primary entity with aggregated data from a secondary entity.

```python
# Each agg value is a function name (static column) or a (function, resolution) tuple.
# Functions: count, area (overlap area), mean, sum, min, max, first
joined_view = aoi.mws.spatial_join(
    aoi.waterbody,
    agg={
        "count": "count",
        "area_in_ha": "sum",
        "kharif": ("mean", "annual"),
    },
)
joined = joined_view.annual
# Resulting columns are prefixed: 'waterbody_count', 'waterbody_area_in_ha', 'waterbody_kharif'
```

- **Scope**: passing a View (`aoi.waterbody`) joins only the instances in that View. Passing a bare entity (`aoi.waterbody.entity`) joins every instance that intersects.
- **Time**: on an `.annual` or `.sub_annual` result, a temporal column of the same resolution is matched per time step, and one of the other temporal resolution per calendar year. On `.static`, temporal columns are reduced over all time steps.
- **Time filters**: `between()` on the primary view does not filter the joined entity's rows. A partial-year filter still joins values from the whole year when matching by calendar year.
- An entity that intersects nothing gets null in every joined column, `count` included.

## 7. Statistical Analysis (`Result.stats`)

All stats methods are available under `result.stats` and return a NEW `Result`.
- Read the computed data with `result.df()` (`result.data` is a Polars LazyFrame)
- Parameters and testing metrics are stored in `result.metadata`
- Any column argument can be a named Polars expression, e.g. `res.stats.change((pl.col("delta_g") / pl.col("rainfall")).alias("g_per_rain"), 2018, 2023)`. Always `.alias(...)` it with a new name.

```python
# Descriptive stats
result.stats.describe(columns=["ndvi", "rainfall"])

# Correlation (pearson, spearman, kendall)
from core_lens.base.namespaces.stats import CorrelateMethod

result.stats.correlate(
    columns=["ndvi", "rainfall"], method=CorrelateMethod.PEARSON, across="entity"
)
# One correlation per entity, over its time series
result.stats.correlate(columns=["ndvi", "rainfall"], group_by="mws_id")
# Partial correlation, controlling for other columns (not available for KENDALL)
result.stats.correlate(columns=["ndvi", "rainfall"], controls=["area_in_ha"])

# Hypothesis Testing (t-test, mann-whitney, wilcoxon, ks, chi-square, kruskal)
# method=None picks a test automatically; more than two groups or periods always use KRUSKAL.
from core_lens.base.namespaces.stats import TestMethod

result.stats.test(
    column="cropping_intensity",
    groups="temperature_zone",
    method=TestMethod.MANN_WHITNEY,
)

# Change Detection (absolute, percentage, trend)
from core_lens.base.namespaces.stats import ChangeMethod

result.stats.change(
    column="tree_cover",
    from_period=2018,
    to_period=2023,
    method=ChangeMethod.PERCENTAGE,
)
# Compare the means of two inclusive periods (absolute and percentage only)
result.stats.change(
    column="tree_cover", from_period=(2015, 2017), to_period=(2021, 2023)
)

# Anomaly Detection
from core_lens.base.namespaces.stats import AnomalyTsMethod, AnomalyCrossMethod

# Mode 1: Cross-sectional (zscore, iqr, percentile, threshold)
result.stats.anomaly(
    column="ndvi",
    mode="cross_sectional",
    method=AnomalyCrossMethod.ZSCORE,
    baseline=(2010, 2020),
)
# Mode 2: Time-series (stl, cusum, mad)
result.stats.anomaly(
    column="ndvi", mode="timeseries", method=AnomalyTsMethod.STL, baseline=(2010, 2018)
)

# Similarity Matching (euclidean, cosine, mahalanobis, manhattan)
from core_lens.base.namespaces.stats import SimilarityMethod

result.stats.similarity(
    target="13_551",
    columns={"rainfall": ("annual", {"year": 2018})},
    method=SimilarityMethod.EUCLIDEAN,
    top_n=10,
)

# Matched controls for many targets -> target | match | similarity_score | distance | rank
result.stats.similarity(
    targets=treated_ids,
    columns=["rainfall", "ndvi"],
    match_on=["aquifer_class"],  # exact match, constant per entity
    candidates=~pl.col("treated"),  # or list of keys
    top_n=3,
)
```

## 8. Plotting and Visualization (`Result.plot`)

Plots are explicitly accessed via the `result.plot` namespace. Maps use Lonboard; charts use Bokeh. By default, charts render the top 10 entities.

```python
from core_lens.base.namespaces.plot import SubplotOn

# Map plotting (geometry is attached automatically). subplot_on needs the enum, not a
# string, and maps only the most recent value of that column.
result.plot.choropleth("ndvi", subplot_on=SubplotOn.SEASON_YEAR)

# Charts
result.plot.timeseries(x="year", y="ndvi", top_n=10)
result.plot.scatter(x="rainfall", y="ndvi", top_n=10)
result.plot.distribution(x="ndvi", top_n=10)
result.plot.correlation(columns=["ndvi", "rainfall"], top_n=10)
result.plot.heatmap(x="year", y="month", value="ndvi", top_n=10)
result.plot.matrix()

# Plotting the AoI boundary itself
aoi.plot()
aoi.plot(overlay=result)
```

## 9. Exporting Results

Exporting uses standalone functions. Do not export massive datasets (like country-wide `mws`) to GeoJSON as it will bloat the file size. Use GeoParquet instead.

```python
from core_lens.export import geoparquet, parquet, geojson

# For results with geometry
geoparquet(result, "output.geoparquet")

# For tabular results without geometry
parquet(result, "output.parquet")
```

## 10. Plugin System (Custom Entities)

You can extend core-lens with custom entities by subclassing `BaseEntity`.

```python
from core_lens.base import BaseEntity


class CustomEntity(BaseEntity):
    @property
    def key_cols(self) -> list[str]:
        return ["custom_id"]

    @property
    def geometry_col(self) -> str:
        return "geometry"

    @property
    def static_path(self) -> str:
        return "custom/static.geoparquet"

    @property
    def annual_path(self) -> str | None:
        return "custom/annual.parquet"

    # Optional: how named AoIs select this entity by default (AoI(scope=...) overrides it)
    aoi_scope = "centroid"


AoI.register(CustomEntity)
```

## Agent Reminders & Pitfalls to Avoid
- **DO NOT** attempt to read parquet files directly using `pandas.read_parquet` or `polars.read_parquet`. Always construct an `AoI` and use the library's materialized `Result` output.
- **DO NOT** assume `annual` or `sub_annual` results contain geometry. Call `.with_geometry()` before `.gdf()` or `geoparquet()`; `choropleth()` attaches it itself.
- **DO NOT** forget to import and register entities before initializing the `AoI`.
- **DO** use Polars expressions (`import polars as pl`) inside `.derive()` and `.aggregate()` methods for maximum performance.
- **DO** always read parameters/testing metrics from `result.metadata` and the computed stats from `result.df()` after running any methods in `result.stats`.
- **DO** read the error message when a call fails: `UnknownColumnError` and `PlaceNotFoundError` list the closest valid names (`e.suggestions`, `e.available`). Fix the name using them rather than guessing.
- **DO NOT** call `.stats`, `.df()`, `.derive()` etc. on a View (`aoi.mws`, `aoi.mws.where(...)`). Materialise first: `aoi.mws.annual.stats`.
- **DO NOT** call `.collect()` on the DataFrame that `.df()` returns: it is already eager. Call `res.collect()` or `res.df()` once.
- **DO NOT** rely on implicit type coercion in queries — `core-lens` requires strictly typed operands under Polars 2.0+.
