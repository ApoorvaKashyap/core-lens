# API Card

A one-page reference for writing CoRE Lens code, including code written by a model. It lists the calls to use, what each returns, and the mistakes that most often break a script.

There are three kinds of object. Knowing which one you hold is most of the work:

| Object | What it is | How you get one |
| --- | --- | --- |
| **View** | A lazy selection of entities. Holds no data. | `aoi.mws`, `view.where(...)`, `view.between(...)` |
| **Result** | Loaded data at one resolution, plus stats and plots. | `view.static`, `view.annual`, `view.sub_annual` |
| **DataFrame** | A plain `polars.DataFrame`. | `result.df()` (or `result.collect()`) |

A View becomes a Result when you pick a resolution. A Result becomes a DataFrame when you call `.df()`.

## The calls

| # | Call | Returns |
| --- | --- | --- |
| 0 | `AoI.register(MWSEntity)`: once per process, before anything else (`from core_lens.entities import MWSEntity`) | None |
| 1 | `AoI.places(data_root)`: the states, districts and tehsils in the data (and basins, where the data has a basin column), with entity counts | DataFrame |
| 2 | `AoI(data_root, district="Nashik", state="Maharashtra")`, or `tehsil=`, `basin=`, `mws_id=`, `bbox=` | AoI |
| 3 | `aoi.mws`: the micro-watersheds in the AoI | View |
| 4 | `view.where(basin="Krishna")`, or any static column or place | View |
| 5 | `view.between(years=(2015, 2021))`: calendar years, inclusive | View |
| 6 | `view.static`, `view.annual`, `view.sub_annual` | Result |
| 7 | `result.with_static(["te_plain_area", "aq_aquifer_class"])`: add static columns to annual or sub-annual rows | Result |
| 8 | `result.derive("ratio", pl.col("a") / pl.col("b"))` | Result |
| 9 | `result.aggregate(pl.mean("x"), by=...)`: `by=None` gives one row per entity, `by="year"` one row per entity per year, `by="all"` one row for the whole AoI | Result |
| 10 | `result.stats.describe / correlate / test / change / anomaly / similarity(...)` | Result |
| 11 | `result.df()`: the data as a DataFrame | DataFrame |

Use `result.columns` or `result.schema` to see which columns are available. Every stats method puts its numbers in the data (`.df()`) and its parameters in `result.metadata`. `method=` takes a plain string (`"spearman"`, `"zscore"`, `"mann-whitney"`) or the enum.

```python
import polars as pl
from core_lens import AoI
from core_lens.entities import MWSEntity, TehsilEntity

AoI.register(MWSEntity)
AoI.register(TehsilEntity)

aoi = AoI("/data", district="Nashik", state="Maharashtra")

annual = (
    aoi.mws.between(years=(2015, 2021))
    .annual.with_static(
        ["te_plain_area"]
    )  # a static column; area_in_ha is already on annual
    .derive("plain_share", pl.col("te_plain_area") / pl.col("area_in_ha"))
)

per_mws = annual.aggregate(pl.mean("plain_share"))  # one row per micro-watershed
# AoI-wide yearly mean: aggregate(by="year") keeps one row per entity, so use Polars
trend = annual.df().group_by("year").agg(pl.mean("dw_precipitation")).sort("year")
corr = annual.stats.correlate(["dw_precipitation", "dw_deltag"], method="spearman").df()
```

## Common mistakes

0. **Forgetting `AoI.register(...)`.** `AoI(...)` and `AoI.places(...)` need the entities registered first.
1. **Stats, plots or `.df()` on a View.** `aoi.mws.stats` raises `NotMaterialisedError`. Pick a resolution first: `aoi.mws.annual.stats`.
2. **Yearly columns on `.static`, or static columns on `.annual`.** Each resolution has its own columns, so check `result.columns`. To use a static column (terrain, aquifer class) in a time series, add it with `with_static([...])` instead of joining by hand.
3. **Places as positional arguments or tuples.** Write `AoI(root, district="Pune", state="Maharashtra")`, not `AoI(root, ("Maharashtra", "Pune"))`. Names are matched leniently, and a warning says what each changed name was read as. An unknown place raises `PlaceNotFoundError` naming the closest places.
4. **A Result where a DataFrame is needed.** Polars functions, `len()`, iteration and plotting libraries need `result.df()`. A DataFrame has no `.stats`, so keep the Result until the analysis is done.
5. **`pl.count()` with no column.** It raises `TypeError` in Polars 2. Use `pl.len()` to count rows, or `pl.count("x")` to count non-null values of `x`.
6. **Expecting `aggregate()` to pool entities.** Every `by` except `"all"` keeps the entity: `by=None` is one row per entity and `by="year"` is one row per entity per year. Use `by="all"` for one row overall, or `result.df().group_by("year")` for a yearly series over the whole AoI.

These forms also work, so code written for Polars still runs: `result.collect()` is the same as `result.df()`, and `result.schema` can be read as a property or called as `result.schema()`.

An unknown column raises `UnknownColumnError` listing the closest names. Read the error and use one of the names it suggests.
