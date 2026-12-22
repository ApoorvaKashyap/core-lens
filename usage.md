# core-lens Usage Guide

`core-lens` is a high-performance Python library designed for querying, filtering, and manipulating large-scale geospatial datasets using deferred execution with Polars.

This guide covers the core concepts and primary workflows for using the library.

## 0. Installation

Install `core-lens` via `pip`. The library provides several optional dependency groups depending on your use case:

```bash
# Default installation (core + spatial querying and export)
pip install core-lens

# Lightweight core-only installation (Polars + core utilities)
pip install "core-lens[core]"

# Full installation with visualization and statistical modeling
pip install "core-lens[full]"
```

> **Note:** GPU acceleration (`core-lens[gpu]` / `core-lens[full-gpu]`) is temporarily paused pending an upstream NVIDIA RAPIDS release supporting Polars 2.0+.

Though it is recommended that you use [uv](https://docs.astral.sh/uv/) for dependency management:

```bash
mkdir core-test && cd core-test
uv init --bare
uv add "core-lens[full]"
```

## 1. Initialization and Registration

The primary entry point for querying data is the **Area of Interest (`AoI`)**. Before an `AoI` can be constructed, the geospatial entities (e.g., Microwatersheds, Tehsils, Waterbodies) must be registered.

```python
from core_lens import AoI
from core_lens.entities import MWSEntity, TehsilEntity

# 1. Register available entities
AoI.register(MWSEntity)
AoI.register(TehsilEntity)

# Path to the root directory containing your parquet files
DATA_ROOT = "path/to/data"
```

## 2. Defining an Area of Interest (AoI)

An `AoI` is scoped to a specific spatial boundary. You must initialize it using **exactly one** of three boundary modes: a bounding box, a Shapely geometry, or named entity filters.

```python
import shapely.geometry as sgeom

# Mode A: Bounding Box (minx, miny, maxx, maxy)
aoi = AoI(DATA_ROOT, bbox=(76.0, 31.0, 78.0, 33.0))

# Mode B: Shapely Geometry
polygon = sgeom.box(76.0, 31.0, 78.0, 33.0)
aoi_geom = AoI(DATA_ROOT, geometry=polygon)

# Mode C: Named Entity Attributes / IDs
# Resolves the geometry of the matching entity (e.g., by tehsil/district or specific ID)
aoi_named = AoI(DATA_ROOT, tehsil="Pangi", district="Chamba")
aoi_id = AoI(DATA_ROOT, mws_id="13_551")
```

## 3. Querying Entities (Lazy Views)

Accessing a registered entity on the `AoI` object (e.g., `aoi.mws`) returns a lazy **`View`**. A View builds up a query plan without reading data rows until you resolve a temporal grain.

### Filtering Views

Views can be chained with different types of filters:

```python
# Base view: All MWS falling within the AoI
mws_view = aoi.mws

# 1. Attribute Filtering
filtered_view = mws_view.where(state="Himachal Pradesh")

# 2. Spatial Filtering (Narrowing down within the AoI)
spatial_view = mws_view.spatial_filter(bbox=(76.5, 31.5, 77.5, 32.5))

# 3. Temporal Filtering (Filters sub-annual/annual data)
from core_lens.base.view import Season

temporal_view = mws_view.between(
    year=(2020, 2022),  # Inclusive year range
    season=Season.KHARIF,  # Filter to specific season
)
```

### Cross-Entity Spatial Joins

You can define a spatial join to enrich one entity with aggregated data from another intersecting entity. This is evaluated lazily when the view is resolved.

```python
# Join MWS with Tehsil entity to calculate the sum of tehsil areas per MWS
joined_view = mws_view.spatial_join(other=aoi.tehsil, agg={"shape_area": "sum"})
```

## 4. Resolving to a `Result`

Once your query is constructed, access the temporal grain (`.static`, `.annual`, or `.sub_annual`) on the `View` to obtain a lazy `Result` (call `.materialise()` if you want to evaluate and cache the graph in memory immediately):

```python
# Resolve the static dataset (one row per entity, includes geometry)
result_static = filtered_view.static

# Resolve annual time-series data (no geometry by default)
result_annual = filtered_view.annual

# Resolve granular sub-annual time-series data (no geometry by default)
result_sub_annual = temporal_view.sub_annual
```

## 5. Working with Results

A `Result` object wraps a Polars `LazyFrame` by default for speed and integrates with GeoPandas when spatial manipulation is required.

```python
# 1. Materialise to a Polars DataFrame or inspect the LazyFrame
pl_df = result_static.df()  # Polars DataFrame
pl_lazy = result_static.lazy()  # Polars LazyFrame

# 2. Decode WKB geometries to Shapely (CPU intensive; static or after .with_geometry())
gdf = result_static.gdf()  # GeoPandas GeoDataFrame

# 3. Data Transformations (Returns a new Result)
# Derive new columns using Polars expressions
import polars as pl

result_derived = result_annual.derive(
    "water_balance", pl.col("dw_precipitation") - pl.col("dw_et")
)

# 4. Fast aggregations (Returns a new Result)
# Group by entity + year ("year"); use by=None for one row per entity, by="all" for one row overall,
# by="all_year" for one pooled row per year across the whole AoI
result_agg = result_derived.aggregate(
    pl.col("water_balance").mean().alias("avg_water_balance"), by="year"
)
```

## 6. Exporting Data

For interoperability, results can be exported to tabular or geospatial formats. Avoid exporting large datasets to GeoJSON due to file size bloat.

```python
from core_lens.export import csv, geojson, geoparquet, parquet

# Geospatial formats (require has_geometry=True: static results, or temporal after .with_geometry())
geoparquet(result_static, "output/mws.geoparquet")
geojson(result_static, "output/mws.geojson")

# Tabular formats (require has_geometry=False: annual / sub_annual / aggregated results)
parquet(result_agg, "output/mws_annual.parquet")
csv(result_agg, "output/mws_annual.csv")
```

## Advanced Configuration

### Custom Seasons

By default, `core-lens` uses Indian agricultural seasons. You can inject a custom `SeasonConfig` at AoI initialization if you need to map time-series data to different date ranges:

```python
from core_lens import SeasonConfig

custom_seasons = SeasonConfig(
    kharif=("06-01", "10-15"), rabi=("10-16", "02-28"), zaid=("03-01", "05-31")
)

aoi = AoI(DATA_ROOT, bbox=(76.0, 31.0, 78.0, 33.0), seasons=custom_seasons)
```
