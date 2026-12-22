"""Tests for ``core_lens.base.result.Result``."""

from __future__ import annotations
from typing import Any

import polars as pl
import pytest

from core_lens.base.result import Result
from core_lens.schema.profile import Resolution


def _make_result(
    entity: Any,
    resolution: Resolution = Resolution.ANNUAL,
    has_geometry: bool = False,
    data: pl.DataFrame | None = None,
    metadata: dict[str, Any] | None = None,
) -> Result:
    """Build a ``Result`` for testing without touching Parquet files.

    Args:
        entity: A ``BaseEntity`` instance.
        resolution: A :class:`~core_lens.schema.profile.Resolution` member.
        has_geometry: Whether the result carries a geometry column.
        data: Custom DataFrame. Defaults to a two-row NDVI frame.
        metadata: Optional metadata dict.

    Returns:
        A ``Result`` ready for assertion.

    """
    if data is None:
        data = pl.DataFrame({"mws_id": ["13_001", "13_002"], "ndvi_mean": [0.45, 0.50]})
    return Result(
        data=data,
        resolution=resolution,
        has_geometry=has_geometry,
        key_cols=["mws_id"],
        entity_name="minimalmws",
        entity=entity,
        metadata=metadata,
    )


class TestResultConstruction:
    def test_attributes_set_correctly(self, entity_cls: Any) -> None:
        entity = entity_cls()
        df = pl.DataFrame({"mws_id": ["1"], "ndvi": [0.4]})
        result = Result(
            data=df,
            resolution=Resolution.ANNUAL,
            has_geometry=False,
            key_cols=["mws_id"],
            entity_name="mws",
            entity=entity,
        )

        assert result.resolution == Resolution.ANNUAL
        assert result.has_geometry is False
        assert result.key_cols == ["mws_id"]
        assert result.entity_name == "mws"
        assert result.entity is entity
        assert result.columns == ["mws_id", "ndvi"]

    def test_metadata_defaults_to_empty_dict(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())

        assert result.metadata == {}

    def test_metadata_stored_when_provided(self, entity_cls: Any) -> None:
        meta = {"method": "pearson", "p_value": 0.003}
        result = _make_result(entity_cls(), metadata=meta)

        assert result.metadata == meta


class TestResultDf:
    def test_df_returns_underlying_frame(self, entity_cls: Any) -> None:
        entity = entity_cls()
        df = pl.DataFrame({"mws_id": ["1"], "val": [42]})
        result = _make_result(entity, data=df)

        from polars.testing import assert_frame_equal

        assert_frame_equal(result.df(), df)


class TestResultLazy:
    def test_lazy_returns_lazyframe(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())

        lazy = result.lazy()

        assert isinstance(lazy, pl.LazyFrame)

    def test_lazy_data_matches_df(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())

        collected = result.lazy().collect(engine="in-memory")

        assert collected.equals(result.df())


class TestResultGdf:
    def test_gdf_raises_when_no_geometry(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls(), has_geometry=False)

        with pytest.raises(TypeError, match="no geometry"):
            result.gdf()


class TestResultWithGeometry:
    def test_with_geometry_is_noop_when_already_has_geometry(
        self, entity_cls: Any
    ) -> None:
        result = _make_result(entity_cls(), has_geometry=True)

        returned = result.with_geometry()

        assert returned is result

    def test_with_geometry_attaches_geometry_column(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls(), has_geometry=False)

        with_geom = result.with_geometry()

        assert with_geom.has_geometry is True
        assert entity_cls().geometry_col in with_geom.columns


class TestResultWithStatic:
    def test_attaches_static_column_to_every_row(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["13_001", "13_001", "13_002"],
                "year": [2021, 2022, 2021],
                "ndvi_mean": [0.4, 0.5, 0.3],
            }
        )
        result = _make_result(entity_cls(), data=df)

        out = result.with_static("district")

        assert out.df().height == 3
        assert out.df()["district"].to_list() == ["TestDistrict"] * 3
        assert out.columns == ["mws_id", "year", "ndvi_mean", "district"]
        assert out.has_geometry is False
        assert out.resolution == Resolution.ANNUAL

    def test_unknown_entity_gets_null(self, entity_cls: Any) -> None:
        df = pl.DataFrame({"mws_id": ["13_001", "99_999"], "ndvi_mean": [0.4, 0.3]})
        result = _make_result(entity_cls(), data=df)

        out = result.with_static(["district"]).df()

        assert out["district"].to_list() == ["TestDistrict", None]

    def test_unknown_column_suggests_close_match(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())
        with pytest.raises(ValueError, match="did you mean \\['district'\\]"):
            result.with_static("distrct")

    def test_existing_column_raises(self, entity_cls: Any) -> None:
        df = pl.DataFrame({"mws_id": ["13_001"], "district": ["X"]})
        result = _make_result(entity_cls(), data=df)
        with pytest.raises(ValueError, match="already exist"):
            result.with_static("district")

    def test_geometry_column_points_to_with_geometry(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())
        with pytest.raises(ValueError, match="with_geometry"):
            result.with_static("geometry")

    def test_static_result_raises(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls(), resolution=Resolution.STATIC)
        with pytest.raises(ValueError, match="already static"):
            result.with_static("district")

    def test_result_without_keys_raises(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls()).aggregate(
            pl.mean("ndvi_mean").alias("m"), by="all"
        )
        with pytest.raises(ValueError, match="no key columns"):
            result.with_static("district")


class TestResultDerive:
    def test_derive_appends_column(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())
        derived = result.derive("double_ndvi", pl.col("ndvi_mean") * 2)

        assert "double_ndvi" in derived.columns
        assert "double_ndvi" not in result.columns

    def test_derive_values_correct(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())
        derived = result.derive("double_ndvi", pl.col("ndvi_mean") * 2)

        expected = result.df()["ndvi_mean"] * 2
        assert derived.df()["double_ndvi"].to_list() == expected.to_list()

    def test_derive_original_unchanged(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())
        result.derive("x", pl.col("ndvi_mean") + 1)

        assert "x" not in result.columns

    def test_derive_is_chainable(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())
        chained = result.derive("a", pl.col("ndvi_mean") * 2).derive(
            "b", pl.col("a") + 1
        )

        assert "a" in chained.columns
        assert "b" in chained.columns

    def test_derive_preserves_metadata(self, entity_cls: Any) -> None:
        meta = {"source": "test"}
        result = _make_result(entity_cls(), metadata=meta)
        derived = result.derive("x", pl.col("ndvi_mean") * 1)

        assert derived.metadata == meta

    def test_to_geopandas(self, entity_cls: Any) -> None:
        import geopandas as gpd
        import shapely.geometry as sgeom

        # Create a tiny DataFrame with WKB geometry
        point = sgeom.Point(0, 0)
        geom_wkb = point.wkb

        data = pl.DataFrame({"mws_id": ["test_id"], "geometry": [geom_wkb]})

        from core_lens.schema.profile import Resolution
        from core_lens.base.result import Result

        result = Result(
            data=data,
            entity=entity_cls(),
            entity_name="minimalmws",
            resolution=Resolution.STATIC,
            key_cols=["mws_id"],
            has_geometry=True,
        )

        gdf_result = result.gdf()
        assert isinstance(gdf_result, gpd.GeoDataFrame)
        assert len(gdf_result) == 1
        assert "mws_id" in gdf_result.columns
        assert gdf_result.geometry.iloc[0] == point


class TestResultAggregate:
    def test_aggregate_without_by_retains_entity_level(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())
        agg = result.aggregate(pl.mean("ndvi_mean"))

        assert len(agg.df()) == 2
        assert "mws_id" in agg.df().columns

    def test_aggregate_by_all_collapses_to_one_row(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["1", "1", "2"],
                "year": [2021, 2022, 2021],
                "ndvi_mean": [0.2, 0.4, 0.6],
            }
        )
        result = _make_result(entity_cls(), resolution=Resolution.ANNUAL, data=df)
        agg = result.aggregate(pl.mean("ndvi_mean").alias("m"), by="all")

        out = agg.df()
        assert out.shape == (1, 1)
        assert out["m"][0] == pytest.approx(0.4)
        assert agg.key_cols == []
        assert agg.has_geometry is False

    def test_aggregate_by_all_year_pools_entities_per_year(
        self, entity_cls: Any
    ) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["1", "1", "1", "2", "2"],
                "year": [2022, 2021, 2021, 2021, 2022],
                "ndvi_mean": [0.5, 0.1, 0.3, 0.8, 0.9],
            }
        )
        result = _make_result(entity_cls(), resolution=Resolution.ANNUAL, data=df)
        agg = result.aggregate(pl.mean("ndvi_mean").alias("m"), by="all_year")

        out = agg.df()
        assert out.columns == ["year", "m"]
        assert out["year"].to_list() == [2021, 2022]
        assert out["m"].to_list() == pytest.approx([0.4, 0.7])
        assert agg.key_cols == []
        assert agg.has_geometry is False

    def test_aggregate_by_all_year_is_pooled_not_mean_of_means(
        self, entity_cls: Any
    ) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["1", "1", "1", "2"],
                "year": [2021] * 4,
                "ndvi_mean": [0.0, 0.0, 0.0, 1.0],
            }
        )
        result = _make_result(entity_cls(), resolution=Resolution.ANNUAL, data=df)
        out = result.aggregate(pl.mean("ndvi_mean"), by="all_year").df()

        assert out["ndvi_mean"][0] == pytest.approx(0.25)

    def test_aggregate_by_all_year_on_sub_annual(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["1", "1", "2", "2"],
                "year": [2021, 2021, 2021, 2022],
                "ndvi": [0.2, 0.4, 0.6, 0.8],
            }
        )
        result = _make_result(entity_cls(), resolution=Resolution.SUB_ANNUAL, data=df)
        out = result.aggregate(pl.len().alias("n"), by="all_year").df()

        assert out.to_dicts() == [{"year": 2021, "n": 3}, {"year": 2022, "n": 1}]

    def test_aggregate_by_all_year_skips_expressions_named_year(
        self, entity_cls: Any
    ) -> None:
        df = pl.DataFrame({"mws_id": ["1", "2"], "year": [2021, 2021], "v": [1, 3]})
        result = _make_result(entity_cls(), resolution=Resolution.ANNUAL, data=df)
        out = result.aggregate(pl.col("year").first(), pl.mean("v"), by="all_year").df()

        assert out.columns == ["year", "v"]

    def test_aggregate_by_all_year_on_static_raises(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls(), resolution=Resolution.STATIC)

        with pytest.raises(ValueError, match="not supported on static"):
            result.aggregate(pl.len(), by="all_year")

    def test_aggregate_by_all_year_needs_a_year_column(self, entity_cls: Any) -> None:
        from core_lens.errors import UnknownColumnError

        df = pl.DataFrame({"mws_id": ["1"], "ndvi_mean": [0.1]})
        result = _make_result(entity_cls(), resolution=Resolution.ANNUAL, data=df)

        with pytest.raises(UnknownColumnError, match="year"):
            result.aggregate(pl.mean("ndvi_mean"), by="all_year")

    def test_aggregate_by_all_on_static_succeeds(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls(), resolution=Resolution.STATIC)
        agg = result.aggregate(pl.len().alias("n"), by="all")

        assert agg.df().height == 1
        assert agg.df()["n"][0] == result.df().height

    def test_aggregate_with_temporal_by_on_sub_annual(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["1", "1", "2"],
                "year": [2021, 2022, 2021],
                "ndvi": [0.4, 0.5, 0.3],
            }
        )
        result = _make_result(entity_cls(), resolution=Resolution.SUB_ANNUAL, data=df)
        agg = result.aggregate(pl.mean("ndvi"), by="year")

        assert "year" in agg.df().columns
        assert "mws_id" in agg.df().columns

    def test_aggregate_on_static_raises(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls(), resolution=Resolution.STATIC)

        with pytest.raises(ValueError, match="not supported on static"):
            result.aggregate(pl.mean("ndvi_mean"))

    def test_aggregate_by_year_on_annual_succeeds(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["1", "1"],
                "year": [2021, 2022],
                "ndvi_mean": [0.4, 0.5],
            }
        )
        result = _make_result(entity_cls(), resolution=Resolution.ANNUAL, data=df)
        agg = result.aggregate(pl.mean("ndvi_mean"), by="year")

        assert "year" in agg.df().columns
        assert "mws_id" in agg.df().columns

    def test_aggregate_sub_annual_only_by_on_annual_raises(
        self, entity_cls: Any
    ) -> None:
        result = _make_result(entity_cls(), resolution=Resolution.ANNUAL)

        with pytest.raises(ValueError, match="requires data at sub_annual resolution"):
            result.aggregate(pl.mean("ndvi_mean"), by="month")

    def test_aggregate_unknown_by_raises(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())

        with pytest.raises(ValueError, match="Unknown grouping"):
            result.aggregate(pl.mean("ndvi_mean"), by="quarter")

    @pytest.mark.parametrize("by", ["month", "year_month", "season", "season_year"])
    def test_sub_annual_only_by_keys_accepted(self, entity_cls: Any, by: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["1"],
                "year": [2022],
                "month": [1],
                "year_month": ["2022-01"],
                "season": ["rabi"],
                "season_year": ["rabi_2022"],
                "ndvi": [0.4],
            }
        )
        result = _make_result(entity_cls(), resolution=Resolution.SUB_ANNUAL, data=df)
        agg = result.aggregate(pl.mean("ndvi"), by=by)

        assert by in agg.df().columns


class TestResultReplace:
    def test_replace_carries_forward_unchanged_fields(self, entity_cls: Any) -> None:
        entity = entity_cls()
        result = _make_result(entity, resolution=Resolution.ANNUAL)
        replaced = result._replace(resolution=Resolution.SUB_ANNUAL)

        assert replaced.resolution == Resolution.SUB_ANNUAL
        assert replaced.entity is entity
        assert replaced.key_cols == result.key_cols
        assert replaced.entity_name == result.entity_name

    def test_replace_metadata_carried_forward(self, entity_cls: Any) -> None:
        meta = {"method": "pearson"}
        result = _make_result(entity_cls(), metadata=meta)
        replaced = result._replace(has_geometry=True)

        assert replaced.metadata == meta


class TestResultCollect:
    def test_collect_matches_df(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())

        assert result.collect().equals(result.df())


class TestResultSchema:
    def test_schema_is_a_property(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())

        assert isinstance(result.schema, pl.Schema)
        assert result.schema == pl.Schema(
            {"mws_id": pl.String, "ndvi_mean": pl.Float64}
        )

    def test_schema_can_also_be_called(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls())

        assert result.schema() == result.schema  # type: ignore[operator]

    def test_schema_follows_derived_columns(self, entity_cls: Any) -> None:
        result = _make_result(entity_cls()).derive("x", pl.col("ndvi_mean") * 2)

        assert "x" in result.schema
