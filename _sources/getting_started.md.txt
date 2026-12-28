# Getting Started

This guide walks you through everything needed to go from zero to a working `core-lens` pipeline: system requirements, installation, expected directory and Parquet layout, registering entities, creating an `AoI`, querying and transforming data, and exporting results.

---

## 1. Requirements

- **Python**: `3.12` or `3.13` (`>= 3.12`)
- **Operating System**: Linux (POSIX)
- **Data Format**: Local or cloud-hosted Parquet / GeoParquet files (WGS-84 / `EPSG:4326` coordinates)

### Optional Dependency Groups

`core-lens` ships with modular extras in `pyproject.toml`:

| Package spec | Included dependencies | When to use |
| :--- | :--- | :--- |
| `core-lens` *(default)* | `core` (`polars`, `pyarrow`, `pydantic`, `loguru`, `awscrt`) + `spatial` (`duckdb`, `geopandas`, `shapely`, `pyproj`, `pyogrio`) | Standard querying, spatial filtering, and Parquet/GeoParquet export |
| `core-lens[core]` | Polars, PyArrow, Pydantic, Loguru, `awscrt` | Lightweight tabular-only environments |
| `core-lens[viz]` | `lonboard`, `geoarrow-rust-core`, `matplotlib`, `bokeh` | Interactive maps and charts |
| `core-lens[stats]` | `scipy`, `statsmodels` | Hypothesis testing, STL anomaly detection, and spatial statistics |
| `core-lens[full]` | `spatial` + `viz` + `stats` | Full feature set (recommended for interactive analysis) |

```{note}
GPU acceleration (`core-lens[gpu]` via NVIDIA RAPIDS `cudf-polars`) is currently paused pending upstream `cudf-polars` support for Polars 2.0+. Queries execute on Polars' CPU engine.
```

---

## 2. Installation

### Using `pip`

```bash
# Default installation (core + spatial querying and export)
pip install core-lens

# Full installation (adds statistical analysis and interactive plotting)
pip install "core-lens[full]"
```

### Using `uv` (Recommended)

```bash
mkdir my-core-lens-project && cd my-core-lens-project
uv init
uv add "core-lens[full]"
```

### Verify Your Installation

Run the package entry point to confirm `core-lens` is installed and inspect its version:

```bash
python -m core_lens
```

---

## 3. Data and File Organization

`core-lens` resolves all entity datasets relative to a single `data_root` — either a local directory path (e.g., `"/data/corestack"`) or a cloud URI prefix (e.g., `"s3://my-bucket/corestack"`).

### Expected Directory Layout

Built-in entities look for specific relative paths under `data_root`:

```text
<data_root>/
├── mws/                        # MWSEntity  -> accessed via aoi.mws
│   ├── static/                 # or static.parquet  (required)
│   │   └── *.parquet
│   ├── annual/                 # or annual.parquet  (required by MWSEntity)
│   │   └── year=2020/*.parquet
│   └── sub-annual/             # or sub-annual.parquet (note the hyphen)
│       └── basin=.../year=.../*.parquet
├── tehsil/                     # TehsilEntity -> accessed via aoi.tehsil
│   └── static.parquet          # (required)
├── waterbodies/                # WaterbodyEntity -> accessed via aoi.waterbody
│   ├── static/                 # or static.parquet  (required)
│   └── annual/                 # or annual.parquet  (required by WaterbodyEntity)
└── farms/                      # FarmEntity -> accessed via aoi.farm
    ├── static.parquet          # (required)
    ├── annual/                 # (required by FarmEntity)
    └── sub_annual/             # (note the underscore)
```

```{important}
For local `data_root` paths, every path declared on a registered entity (`static_path`, and `annual_path` / `sub_annual_path` if not `None`) must exist on disk when that entity is first accessed (or immediately if `AoI(..., validate_all=True)` is set).

If your dataset only contains a subset of resolutions (for example, `static` and `annual` without `sub-annual`), define a custom `BaseEntity` subclass that only declares the paths you have. See the [Plugin System](plugins.md) guide for details.
```

#### Single Files vs. Partitioned Directories

For both local and cloud paths, `core-lens` supports:

- **Single Parquet files**: e.g., `tehsil/static.parquet` or `mws/static.parquet` (if an entity declares `"mws/static"` without an extension, `core-lens` automatically checks for `"mws/static.parquet"` as well).
- **Hive-partitioned directories**: e.g., `mws/annual/year=2021/part-0.parquet`. When scanning a directory, `core-lens` globs `**/*.parquet` with `hive_partitioning=True`, so auxiliary non-Parquet files (such as a `data_dictionary.csv`) in the same folder will not break schema detection.

### Parquet Schema Requirements

`core-lens` inspects Parquet footer metadata on first access (`SchemaProfile`) to infer column roles automatically:

1. **Static dataset (mandatory)**:
   - **Key column(s)**: Unique identifier column(s) declared by the entity (e.g., `mws_id`, `tehsil_id`, `wb_id`, `farm_id`).
   - **Geometry column**: Named `geometry` for built-in entities, storing **WGS-84 (`EPSG:4326`)** geometries as WKB bytes (`Binary` or GeoArrow `geoarrow.wkb`), WKT strings (`String`), or a float latitude column paired with a `lon` / `lng` / `longitude` column.
   - **Optional bounding-box columns**: Pre-computed bounds speed up spatial index construction by avoiding a full WKB decode. Recognized patterns are `(minx, miny, maxx, maxy)`, `(xmin, ymin, xmax, ymax)`, `(bbox_minx, bbox_miny, bbox_maxx, bbox_maxy)`, or `(lon_min, lat_min, lon_max, lat_max)` — either as top-level columns or nested inside a Polars `Struct` column (e.g., `bbox.xmin`, `bbox.ymin`, `bbox.xmax`, `bbox.ymax`).
   - **Attribute columns**: Any additional columns (e.g., `state`, `district`, `tehsil`, `area_in_ha`) are automatically surfaced for `.where(...)` filtering and AoI boundary lookups.
2. **Annual dataset (optional)**:
   - Must contain the entity's **key column(s)** and a **time column** (automatically matched from `year`, `date`, `time`, `period`, `annual_date`, `sub_annual_date`, `obs_date`, an `Int32`/`Int64` column containing `"year"`, or a `Date`/`Datetime` column).
3. **Sub-annual dataset (optional)**:
   - Must contain the entity's **key column(s)** and a **`Date` / `Datetime` time column** (e.g., `date`, `sub_annual_date`). Seasonal filtering and temporal groupings (`month`, `year_month`, `season`, `season_year`) are derived automatically from this column.

```{note}
On the first spatial operation against a static file or directory, `core-lens` writes a `.bbox_index.parquet` sidecar file in `~/.cache/core_lens/` (keyed by a hash of the resolved path or cloud URI) so subsequent runs initialize in sub-second time without modifying the data directory.
```

---

## 4. Registering Entities

Before creating an `AoI`, register the entity classes you plan to query using `AoI.register()`. Registration is explicit and applies process-wide.

```python
from core_lens import AoI
from core_lens.entities import MWSEntity, TehsilEntity, WaterbodyEntity

AoI.register(MWSEntity)
AoI.register(TehsilEntity)
AoI.register(WaterbodyEntity)

print(AoI.registered_entities())
# ['mws', 'tehsil', 'waterbody']
```

Each registered class becomes an attribute on every `AoI` instance, named by stripping a trailing `"Entity"` suffix and lowercasing:

- `MWSEntity` → `aoi.mws`
- `TehsilEntity` → `aoi.tehsil`
- `WaterbodyEntity` → `aoi.waterbody`

---

## 5. Instantiating an `AoI`

An `AoI` (Area of Interest) binds your `data_root` to a spatial boundary. You must provide `data_root` and **exactly one** of the three mutually exclusive boundary modes:

### Mode A: Named Entity Attributes or IDs

Filter by any static attribute or key column present in a registered entity. Matching rows are unioned into the AoI boundary geometry:

```python
# By administrative unit attributes (present in tehsil or mws static tables)
aoi = AoI("/path/to/data", tehsil="Pangi", district="Chamba")

# By specific entity ID(s)
aoi_ids = AoI("/path/to/data", mws_id=["13_001", "13_002"])

# By basin: `basin=` maps to the data's basin column (ba_name, basin_name or basin)
aoi_basin = AoI("/path/to/data", basin="Krishna")
```

#### Scoping entities by attribute or by polygon

A named AoI selects the instances of each entity by matching the place columns (`scope="attribute"`, the default). `scope=` switches an entity to the resolved boundary polygon instead: `"centroid"` keeps entities whose centroid lies inside it, and `"area"` keeps those with at least half of their area inside. A string applies to every entity; a dict sets it per entity:

```python
# Micro-watersheds by attribute, waterbodies by centroid inside the tehsil polygon
aoi = AoI("/path/to/data", tehsil="Banka", scope={"waterbody": "centroid"})
```

An entity class can also set `aoi_scope = "centroid"` to make that its default; the `scope=` argument overrides it. `scope=` only applies to named places: `bbox=` and `geometry=` AoIs always scope by polygon.

#### Which places are covered?

`AoI.places()` lists the place combinations in a data root, with the number of entities in each. It reads only the place columns of one static table:

```python
AoI.places("/path/to/data")
# state | district | tehsil | ba_name | n_mws

AoI.places("/path/to/data", levels=["state", "district"])
```

Levels are `state`, `district`, `tehsil`, `village` and `basin` (all but `village` by default). Columns keep their names in the data, so values can be passed straight to `AoI(...)`.

#### Lenient place names

Place values (state, district, tehsil, village, basin) are matched the way people write them:

- **Case, spacing and punctuation** are ignored: `district="NASHIK "` reads as `"Nashik"`.
- **Small spelling differences** are accepted when only one name is close (at least 85% similar): `district="Nasik"` reads as `"Nashik"`.
- **Top-down:** a district is looked up only in the given state, a tehsil only in the given district, and so on.

When a name is read as something else, a `UserWarning` says so (`AoI: read district='Nasik' as 'Nashik'.`), and `aoi.place_matches` records how every name was read. A name that matches nothing, or matches several names equally well, raises `PlaceNotFoundError` (a `ValueError`) listing the closest names. Key columns such as `mws_id` are always matched exactly.

### Mode B: Bounding Box (`bbox`)

Pass a `(minx, miny, maxx, maxy)` tuple in WGS-84 longitude/latitude degrees:

```python
aoi = AoI("/path/to/data", bbox=(76.0, 32.5, 76.8, 33.2))
```

### Mode C: Shapely Geometry (`geometry`)

Pass any `shapely` Polygon or MultiPolygon directly:

```python
import shapely.geometry as sgeom

polygon = sgeom.box(76.0, 32.5, 76.8, 33.2)
aoi = AoI("/path/to/data", geometry=polygon)
```

### Optional `AoI` Configuration

- **Custom Seasons (`seasons`)**: Override the default Indian agricultural seasons (`kharif=("07-01", "10-31")`, `rabi=("11-01", "03-31")`, `zaid=("04-01", "06-30")`) with `SeasonConfig`:

  ```python
  from core_lens import AoI, SeasonConfig

  custom_seasons = SeasonConfig(
      kharif=("06-15", "10-15"),
      rabi=("10-16", "02-28"),
      zaid=("03-01", "06-14"),
  )
  aoi = AoI("/path/to/data", tehsil="Pangi", seasons=custom_seasons)
  ```

- **Cloud Storage (`storage_options`)**: Read directly from S3, GCS, or Azure by passing a cloud URI as `data_root` and optional `storage_options` (when `None`, ambient credentials such as environment variables or `~/.aws/` are used):

  ```python
  aoi = AoI(
      "s3://my-bucket/core-lens-data",
      tehsil="Pangi",
      storage_options={"region": "ap-south-1"},
  )
  ```

- **Eager Validation (`validate_all`)**: By default, entity files are validated lazily when first accessed. Pass `validate_all=True` (or call `aoi.validate()`) to verify every registered entity immediately at startup.

---

## 6. Querying Data with Lazy `View`s

Accessing a registered entity on an `AoI` (e.g., `aoi.mws`) returns a lazy, immutable `View` scoped to the AoI boundary. No Parquet data rows are read until you materialise a resolution.

```python
from core_lens.base.view import Season

# Scoped View of all microwatersheds intersecting the AoI
mws_view = aoi.mws

# 1. Attribute filtering (AND-ed)
filtered = mws_view.where(state="Himachal Pradesh")

# 2. Further spatial refinement within the AoI
narrowed = filtered.spatial_filter(
    bbox=(76.2, 32.6, 76.6, 33.0),
    relationship="area",  # "centroid" (default) or "area"
    threshold=0.5,
)

# 3. Temporal filtering (date range or agronomic season)
annual_view = filtered.between("2018-01-01", "2023-12-31")
kharif_view = filtered.between(season=Season.KHARIF, year=(2020, 2023))
```

You can also perform cross-entity spatial joins lazily before materialising:

```python
joined_view = aoi.mws.spatial_join(
    aoi.waterbody,
    agg={"area_in_ha": "sum"},
)
```

---

## 7. Materialising to `Result` and Transforming Data

Resolve a `View` at one of three temporal resolutions to obtain a `Result` (which wraps a Polars `LazyFrame`):

- **`.static`**: One row per entity, with `has_geometry=True`.
- **`.annual`**: Yearly time-series (years are calendar years, January to December), with `has_geometry=False` by default.
- **`.sub_annual`**: High-frequency time-series with derived `year`, `month`, `year_month`, `season`, and `season_year` columns, with `has_geometry=False` by default.

```python
import polars as pl

static_res = filtered.static
annual_res = annual_view.annual
sub_annual_res = kharif_view.sub_annual

# Derive computed columns using Polars expressions (still lazy)
enriched = annual_res.derive(
    "water_balance",
    pl.col("dw_precipitation") - pl.col("dw_et"),
)

# Aggregate across time or per entity
# Valid `by` values: None (per entity), "all" (one row for the whole AoI), "year"
# (per entity and year), "all_year" (one pooled row per year for the whole AoI),
# and for sub_annual: "month", "year_month", "season", "season_year"
mean_balance = enriched.aggregate(
    pl.mean("water_balance").alias("mean_water_balance"),
    by=None,
)

# Collect into an eager Polars DataFrame or GeoPandas GeoDataFrame
df = mean_balance.df()
gdf = mean_balance.with_geometry().gdf()  # attach static geometry first
```

```{tip}
Keep computations in Polars (`Result.derive`, `Result.aggregate`, `Result.df()`, or `Result.lazy()`) whenever possible. Only call `.with_geometry()` and `.gdf()` when you actually need Shapely geometry objects or spatial exports.
```

---

## 8. Statistical Analysis and Visualisation

Every `Result` exposes `.stats` and `.plot` namespaces:

```python
from core_lens.base.namespaces.stats import ChangeMethod, CorrelateMethod

# Descriptive statistics per entity
summary = annual_res.stats.describe(columns=["dw_precipitation", "dw_et"], by="entity")

# Change between two periods
et_change = annual_res.stats.change(
    column="dw_et",
    from_period=2018,
    to_period=2023,
    method=ChangeMethod.PERCENTAGE,
)

# Interactive Lonboard map (overlay requires geometry or auto-joins it)
aoi_map = aoi.plot(overlay=et_change.with_geometry())
aoi_map.to_html("aoi_et_change.html")
```

See [Statistical Analysis](stats.md) and [Visualisation and Plots](plots.md) for the full set of methods.

---

## 9. Exporting Results

Use `core_lens.export` to write `Result` objects to tabular or geospatial formats:

- **Tabular exports** (`parquet`, `csv`, `json`): require `has_geometry=False` (they raise `TypeError` if geometry is present).
- **Geospatial exports** (`geoparquet`, `geojson`): require `has_geometry=True` (call `.with_geometry()` on annual or sub-annual results first).

```python
from core_lens.export import csv, geojson, geoparquet, json, parquet

# 1. Tabular export (annual/sub_annual/stats results without geometry)
parquet(summary, "outputs/mws_summary.parquet", compression="zstd")
csv(summary, "outputs/mws_summary.csv")
json(summary, "outputs/mws_summary.json", pretty=True)

# 2. Geospatial export (static results, or temporal results after .with_geometry())
spatial_res = et_change.with_geometry()
geoparquet(spatial_res, "outputs/et_change.geoparquet", compression="ZSTD")
geojson(spatial_res, "outputs/et_change.geojson")
```

See [Data Export](export.md) for partitioning and streaming options.

---

## 10. Complete End-to-End Sample Script

The script below puts every step together into a single runnable workflow — from logging setup and entity registration to querying, statistical analysis, visualisation, and exporting results.

```python
"""Complete end-to-end CoreLens workflow."""

from __future__ import annotations

import pathlib
import sys

import polars as pl
from bokeh.io import save
from bokeh.resources import CDN
from loguru import logger

from core_lens import AoI, SeasonConfig
from core_lens.base.namespaces.stats import ChangeMethod
from core_lens.base.view import Season
from core_lens.entities import MWSEntity, TehsilEntity
from core_lens.export import csv, geojson, geoparquet, parquet


def main() -> None:
    # 1. (Optional) Enable internal CoreLens logs for visibility
    logger.enable("core_lens")
    logger.add(sys.stdout, level="INFO")

    data_root = "/path/to/data"
    output_dir = pathlib.Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Register entities before instantiating an AoI
    AoI.register(TehsilEntity)
    AoI.register(MWSEntity)

    # 3. Define an Area of Interest (with optional custom season boundaries)
    seasons = SeasonConfig(
        kharif=("07-01", "10-31"),
        rabi=("11-01", "03-31"),
        zaid=("04-01", "06-30"),
    )
    aoi = AoI(data_root, tehsil="Pangi", district="Chamba", seasons=seasons)

    # 4. Build lazy queries (Views) — no Parquet data is scanned yet
    mws_view = aoi.mws
    annual_view = mws_view.between("2018-01-01", "2023-12-31")
    kharif_view = mws_view.between(season=Season.KHARIF, year=(2020, 2023))

    # 5. Materialise Results and derive / aggregate metrics
    static_res = mws_view.static
    print(f"Microwatersheds in AoI: {static_res.df().height}")

    annual_res = annual_view.annual.derive(
        "water_balance",
        pl.col("dw_precipitation") - pl.col("dw_et"),
    )

    kharif_summary = kharif_view.sub_annual.aggregate(
        pl.mean("df_precipitation").alias("mean_kharif_precip"),
        pl.mean("df_et").alias("mean_kharif_et"),
        by="season_year",
    )

    # 6. Run statistical analysis
    et_change = annual_res.stats.change(
        column="dw_et",
        from_period=2018,
        to_period=2023,
        method=ChangeMethod.PERCENTAGE,
    )
    print("ET change (2018 -> 2023) preview:")
    print(et_change.df().head(5))

    # 7. Generate interactive visualisations
    trend_fig = annual_res.plot.timeseries(x="year", y="water_balance", aggregate=True)
    save(
        trend_fig,
        filename=str(output_dir / "water_balance_trend.html"),
        resources=CDN,
        title="Annual Water Balance Trend",
    )

    aoi_map = aoi.plot(overlay=et_change.with_geometry())
    aoi_map.to_html(str(output_dir / "aoi_et_change.html"))

    # 8. Export tabular and geospatial results
    parquet(kharif_summary, output_dir / "kharif_summary.parquet", compression="zstd")
    csv(et_change, output_dir / "et_change.csv")

    spatial_et_change = et_change.with_geometry()
    geoparquet(
        spatial_et_change, output_dir / "et_change.geoparquet", compression="ZSTD"
    )
    geojson(spatial_et_change, output_dir / "et_change.geojson")


if __name__ == "__main__":
    main()
```
