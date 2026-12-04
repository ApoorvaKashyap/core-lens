# Quickstart

For a full walkthrough covering system requirements, directory layout, Parquet schemas, and an end-to-end runnable script, see [Getting Started](getting_started.md).

## Installation

```bash
pip install core-lens
```

For statistical analysis and interactive plotting extras, install with `[full]`:

```bash
pip install "core-lens[full]"
```

```{note}
GPU acceleration (`core-lens[gpu]` via `cudf-polars`) is temporarily paused pending an upstream NVIDIA RAPIDS release supporting Polars 2.0+. Queries currently execute via Polars' CPU engine.
```

## Basic Usage

Before querying, you must register the entities you plan to use:

```python
from core_lens import AoI
from core_lens.entities import MWSEntity, TehsilEntity

# Register entities
AoI.register(MWSEntity)
AoI.register(TehsilEntity)
```

Create an `AoI` (Area of Interest) by specifying `data_root` (a local path or a cloud URI like `s3://bucket/data`) and your boundary (either by named attributes/IDs, bounding box, or Shapely geometry):

```python
# Create an AoI scoped to a specific Tehsil using a local path
aoi = AoI(data_root="/path/to/data", tehsil="Pangi")

# Or scope it directly to a specific list of entity IDs using an S3 bucket
aoi_specific = AoI(
    data_root="s3://my-cloud-bucket/core-lens-data", mws_id=["13_001", "13_002"]
)

# Access entities scoped to this AoI (returns a lazy View):
mws_view = aoi.mws

# Resolve the static data query to a Result:
static_result = mws_view.static
# Materialise as a GeoDataFrame (or use .df() for a Polars DataFrame):
gdf = static_result.gdf()

# Plot the AoI and its microwatersheds on an interactive map
aoi.plot(overlay=static_result)
```
