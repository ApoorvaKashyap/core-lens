# Example Queries

## Attribute & Spatial Filtering

Chain `.where()` and `.spatial_filter()` on any entity `View`. Multiple keyword arguments in `.where()` are AND-ed, and list values match with `is_in` (or list containment on list-typed columns):

```python
# Attribute filtering on static columns
barmer_mws = aoi.mws.where(ba_name="Barmer", state="Rajasthan")

# Filter by a list of IDs
subset = aoi.mws.where(mws_id=["13_001", "13_002"])

# Place values are matched leniently, as in AoI(...); basin= maps to the basin column
nashik = aoi.mws.where(
    district="nasik"
)  # UserWarning: read district='nasik' as 'Nashik'
krishna = aoi.mws.where(basin="Krishna")

# Refine spatially using centroid (default) or area coverage threshold
narrowed = aoi.mws.spatial_filter(
    bbox=(76.2, 32.6, 76.6, 33.0),
    relationship="area",
    threshold=0.5,
)
```

### Errors that suggest alternatives

`where()` checks its arguments against the static data instead of returning an empty or broken View:

- **Unknown column:** raises `UnknownColumnError` naming the closest columns, e.g. `View.where: unknown column in the static data for entity 'mws': 'distrct': did you mean ['district']?`.
- **Unknown place name:** raises `PlaceNotFoundError` naming the closest places.
- **Valid names that match nothing in this view** (for example a tehsil outside the AoI): returns an empty View. `where()` itself reads no data, so the `UserWarning` is given the first time the result's data is collected (`.df()` or `.collect()`), once.

The same `UnknownColumnError` is raised by `Result.derive`, `Result.aggregate`, `Result.with_static` and every `result.stats` method when they are given a column that does not exist. It subclasses both `ValueError` and Polars' `ColumnNotFoundError`, and carries `missing`, `suggestions` and `available` attributes:

```python
from core_lens import UnknownColumnError

try:
    res.derive("rain_x2", pl.col("precipitation") * 2)
except UnknownColumnError as e:
    print(e.suggestions)  # {'precipitation': ['dw_precipitation']}
```

## Time & Seasonal Filtering

Filter time-series data by calendar year, exact ISO-8601 dates, or agronomic seasons.

```{note}
All year labels in `core-lens` are **calendar years** (1 January to 31 December). On annual data, `year=2021` covers January to December 2021, not the agricultural year 2021–22. The `year` column derived on sub-annual results is also the calendar year of each observation's date.
```

```python
from core_lens.base.view import Season

# Calendar-year range (inclusive); works for annual and sub-annual data
annual_data = aoi.mws.between(years=(2015, 2021)).annual
one_year = aoi.mws.between(years=2020).sub_annual

# Exact date range
annual_data = aoi.mws.between("2010-01-01", "2023-12-31").annual

# Season-based filtering (uses SeasonConfig defaults when `seasons=` is not passed to AoI:
# kharif=("07-01", "10-31"), rabi=("11-01", "03-31"), zaid=("04-01", "06-30"))
kharif_2020 = aoi.mws.between(season=Season.KHARIF, year=2020).sub_annual

# The windows actually used are recorded on the result (and kept by derive,
# aggregate and stats methods), so the season definition travels with the output
kharif_2020.metadata["season_windows"]  # {"kharif": ("07-01", "10-31"), ...}
# True unless AoI(seasons=...) was passed
kharif_2020.metadata["season_windows_default"]

# Inclusive year range for a season
kharif_range = aoi.mws.between(season=Season.KHARIF, year=(2018, 2023)).sub_annual

# Current season based on today's date
current = aoi.mws.between(season=Season.CURRENT).sub_annual
```

## Static Columns on Time Series

Static attributes (area, aquifer class, terrain, basin, ...) live in the entity's static file. Attach them to every row of an annual or sub-annual result with `with_static`, instead of joining by hand:

```python
# Column names other than area_in_ha are illustrative; check your static schema.
res = aoi.mws.between(years=(2015, 2021)).annual.with_static(
    ["area_in_ha", "aquifer_class"]
)
res = res.derive("forest_share", pl.col("forest_area") / pl.col("area_in_ha"))
```

Only the key columns and the requested columns are read, for the entities in the result. Unknown names raise a `ValueError` that lists close matches; use `with_geometry()` for the geometry column.

## Aggregations & Derived Columns

Compute aggregates or derive new columns on a `Result` using Polars syntax:

```python
import polars as pl

# 1. Derive new columns (works on any Result)
res_annual = aoi.mws.annual
derived_res = res_annual.derive(
    "drought_flag", pl.when(pl.col("rainfall") < 500).then(1).otherwise(0)
)

# 2. Aggregate (temporal groupings like "month" require sub_annual; "year" works on annual too)
res_sub_annual = aoi.mws.sub_annual
monthly_avg = res_sub_annual.aggregate(pl.mean("ndvi"), by="month")
seasonal_avg = res_sub_annual.aggregate(pl.mean("ndvi"), by="season_year")

# Collapse across all time per entity (by=None): one row per entity
entity_avg = res_annual.aggregate(pl.mean("ndvi").alias("mean_ndvi"), by=None)

# Collapse everything into a single row for the whole AoI (by="all");
# also works on static results. The result has no key columns.
aoi_avg = res_annual.aggregate(pl.mean("ndvi").alias("mean_ndvi"), by="all")

# One row per year for the whole AoI (by="all_year"), sorted by year. Every
# entity is pooled within each year, so this is a pooled mean over all rows,
# not a mean of per-entity means. Works on annual and sub_annual results; the
# result has no key columns or geometry.
aoi_trend = res_annual.aggregate(pl.mean("ndvi").alias("mean_ndvi"), by="all_year")
aoi_trend.plot.timeseries(x="year", y="mean_ndvi")  # one line, no per-entity tab
```

## Filtering, Joining and Wrapping Results

`Result.filter` and `Result.join` keep you in the `Result` API, so `stats`, `plot` and `with_static` still work on the output. `Result.from_frame` wraps a Polars frame you computed yourself:

```python
from core_lens.base.result import Result

# Keep rows; takes Polars expressions and column=value constraints
dry_2022 = annual_res.filter(pl.col("rainfall") < 500, year=2022)

# Join two results (default: on the key columns, plus year when both have it)
both = ndvi_res.join(rain_res)
labelled = annual_res.join(labels_df, on="mws_id", how="inner")

# Wrap a plain Polars frame so it behaves like an existing result
subset = Result.from_frame(annual_res.df().head(100), like=annual_res)
subset.stats.describe(["rainfall"])
```

`Result.collect()` is an alias of `Result.df()`, and `Result.schema` gives column names and dtypes without collecting the data. Calling a `Result` method such as `.stats` on a `View` raises an `AttributeError` that says to materialise it first (`view.annual.stats`).

## Cross-Entity Spatial Joins

Spatially join data from two different entities (e.g., Microwatersheds and Waterbodies or a custom `ForestEntity`):

```python
# Join static attributes (shorthand string assumes static resolution)
joined_view = aoi.mws.spatial_join(
    aoi.waterbody,
    agg={"count": "count", "area_in_ha": "sum"},
)

# Join temporal columns from annual/sub_annual files using (agg_fn, resolution)
joined_temporal = aoi.mws.spatial_join(
    aoi.waterbody,
    agg={
        "area_in_ha": "sum",
        "kharif": ("mean", "annual"),
    },
)

# Resolve the joined view at the desired resolution
res = joined_temporal.annual
```

Joined columns are prefixed with the secondary entity's name (e.g., `waterbody_count`, `waterbody_area_in_ha`, `waterbody_kharif`).

When the secondary entity is a `View` such as `aoi.waterbody`, only the instances in that View are joined, so an AoI's scope (`where`, `spatial_filter` or `AoI(scope=...)`) carries over. Passing a bare entity joins every instance that intersects the primary geometries.

On an annual or sub-annual result, a temporal column of the same resolution is joined per time step: each year of `joined_temporal.annual` gets that year's aggregate. A column of the other temporal resolution is matched on the calendar year: `("mean", "sub_annual")` on an annual result aggregates only that year's sub-annual rows, and `("mean", "annual")` on a sub-annual result repeats each annual value on the rows of its own year. On a static result, temporal columns are reduced over all time steps.

```{note}
Cross-entity spatial joins are recorded lazily on the `View` and evaluated when you access a resolution property (`.static`, `.annual`, or `.sub_annual`).
```
