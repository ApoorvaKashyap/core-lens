# Plugin System

You can extend CoreLens with your own geospatial entities by subclassing `BaseEntity` from `core_lens.base`.

## Minimal Entity

Every subclass must implement three properties:

- `key_cols`: list of column name(s) that uniquely identify an entity instance.
- `geometry_col`: name of the geometry column in the static file (WGS-84 / `EPSG:4326`).
- `static_path`: path to the static Parquet/GeoParquet file or Hive-partitioned directory (relative to `AoI.data_root`, or an absolute path / cloud URI).

Optionally, override `annual_path` and/or `sub_annual_path` to expose temporal resolutions:

```python
from core_lens import AoI
from core_lens.base import BaseEntity


class ForestEntity(BaseEntity):
    @property
    def key_cols(self) -> list[str]:
        return ["forest_id"]

    @property
    def geometry_col(self) -> str:
        return "geometry"

    @property
    def static_path(self) -> str:
        return "forest/static.parquet"  # Relative to AoI data_root

    @property
    def annual_path(self) -> str | None:
        return "forest/annual"

    @property
    def sub_annual_path(self) -> str | None:
        return "forest/sub_annual"


# Register before instantiating any AoI
AoI.register(ForestEntity)
```

Once registered, the entity is available on every `AoI` instance using its lowercased class name with any trailing `"Entity"` suffix removed (e.g., `ForestEntity` → `aoi.forest`):

```python
aoi = AoI("/path/to/data", bbox=(76.0, 31.0, 78.0, 33.0))
forest_df = aoi.forest.annual.df()
```

## Explicit Schema Profiles

By default, `BaseEntity` inspects Parquet footer metadata on first access to auto-detect `geometry_type` (`"wkb"`, `"wkt"`, or `"latlon"`), bounding-box columns, and time columns. To skip auto-detection or configure non-standard column roles explicitly, override `schema_profile`:

```python
from core_lens.schema.profile import SchemaProfile


class CustomEntity(BaseEntity):
    ...

    @property
    def schema_profile(self) -> SchemaProfile:
        if not hasattr(self, "_schema_profile"):
            self._schema_profile = SchemaProfile(
                key_cols=["custom_id"],
                geometry_col="geometry",
                geometry_type="wkb",
                annual_time_col="year",
                sub_annual_time_col=None,
                bbox_cols=("bbox.xmin", "bbox.ymin", "bbox.xmax", "bbox.ymax"),
            )
        return self._schema_profile
```

## Validation & Deregistration

- **Absolute local paths** are validated immediately during `AoI.register()`.
- **Relative paths and cloud URIs** are validated when the entity is first accessed on an `AoI` (or immediately if `AoI(..., validate_all=True)` is passed).
- Any missing file, missing key/geometry column, or unsupported geometry type raises `EntityValidationError`.
- Use `AoI.deregister(ForestEntity)` to remove an entity from the process-wide registry (primarily useful in tests).
