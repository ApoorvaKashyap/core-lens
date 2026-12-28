# Visualisation and Plots

The `result.plot` namespace provides integrated plotting capabilities (requires `core-lens[viz]` or `core-lens[full]`):

- **Spatial maps** (`result.plot.choropleth` and `aoi.plot`) use **Lonboard** with zero-copy GeoArrow memory mapping directly from Polars. They return a `MapWithLegend` (or `lonboard.Map`) that renders directly in Jupyter notebooks and can be saved to a standalone webpage via `.to_html("map.html")`.
- **Charts and timeseries** (`timeseries`, `scatter`, `distribution`, `correlation`, `heatmap`, `matrix`) use **Bokeh**. They return a Bokeh `Figure`, `Tabs`, or `gridplot` object that can be displayed via `bokeh.io.show` or saved via `bokeh.io.save`.

## AoI Overview Map

Plot the `AoI` boundary with an optional `Result` overlay (geometry is attached automatically if missing):

```python
aoi_map = aoi.plot(overlay=aoi.mws.static)
aoi_map.to_html("aoi_map.html")
```

## Choropleth Maps

Generate interactive maps coloured by a specific column. If the `Result` does not have geometry attached, `choropleth()` attaches it automatically via `.with_geometry()`:

```python
from core_lens.base.namespaces.plot import SubplotOn

res = aoi.mws.annual
map_view = res.plot.choropleth(column="dw_et")
map_view.to_html("et_choropleth.html")

# Optionally filter to the most recent value of a temporal dimension
latest_map = res.plot.choropleth(
    column="dw_et",
    subplot_on=SubplotOn.YEAR,
    v_min=0.0,
    v_max=1000.0,
)
```

## Timeseries Plots

Plot timeseries data. You can render a dual-tab view (per-entity top `N` and aggregated mean) or only the aggregated panel (`aggregate=True`). A result with no key columns, such as `aggregate(..., by="all_year")`, has no entities to split out and always returns the single aggregated figure:

```python
from bokeh.io import save, show
from bokeh.resources import CDN

# Aggregate timeseries
fig_agg = res.plot.timeseries(x="year", y="ndvi", aggregate=True)
show(fig_agg)

# Timeseries for top entities, saved to HTML
fig_top = res.plot.timeseries(x="year", y=["ndvi", "rainfall"], top_n=5)
save(fig_top, filename="timeseries.html", resources=CDN, title="Timeseries")
```

## Scatter, Distribution & Heatmaps

Explore relationships, distributions, and 2D category pivots in the data:

```python
# Scatter plot
scatter_fig = res.plot.scatter(x="rainfall", y="ndvi", top_n=10)

# Histogram / Distribution
dist_fig = res.plot.distribution(x=["ndvi", "rainfall"], top_n=10)

# 2D heatmap pivoted by x and y categories (mean aggregation)
heatmap_fig = res.plot.heatmap(x="year", y="district", value="ndvi")
```

## Correlation Heatmaps & Scatter Matrices

Visualise pairwise relationships across numeric variables:

```python
# Heatmap of correlation matrix
corr_fig = res.plot.correlation(columns=["ndvi", "rainfall", "temperature"])

# Scatter matrix (pairs plot)
matrix_fig = res.plot.matrix()
```
