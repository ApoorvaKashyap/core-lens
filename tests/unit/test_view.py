"""Tests for ``core_lens.base.view.View``."""

from __future__ import annotations
from typing import Any

import polars as pl
import pytest

from core_lens.base.view import View, Season


def _make_view(entity: Any, entity_name: str = "minimalmws") -> View:
    """Create a ``View`` with an empty keys frame for testing filter logic.

    Args:
        entity: A ``BaseEntity`` instance.
        entity_name: Name to assign to the view.

    Returns:
        A ``View`` with no keys and no filters.

    """
    keys = pl.DataFrame({"mws_id": []}, schema={"mws_id": pl.String})
    return View(keys=keys, entity=entity, entity_name=entity_name)


class TestViewWhere:
    def test_view_where(self, entity_cls_full: Any) -> None:
        view = _make_view(entity_cls_full())
        view.keys = pl.LazyFrame({"mws_id": ["13_001"]})
        result = view.where(district="TestDistrict")
        assert result.keys.collect(engine="in-memory").height > 0
        assert result.entity is view.entity


class TestViewConstruction:
    def test_stores_all_fields(self, entity_cls: Any) -> None:
        entity = entity_cls()
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        view = View(keys=keys, entity=entity, entity_name="mws")

        assert view.entity is entity
        assert view.entity_name == "mws"
        assert view.time_filter is None
        assert view.join_spec is None

    def test_optional_fields_default_to_none(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())

        assert view.time_filter is None
        assert view.join_spec is None


class TestViewBetweenDateRange:
    def test_date_range_stored_correctly(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())
        result = view.between("2010-01-01", "2023-12-31")

        assert result.time_filter == {"start": "2010-01-01", "end": "2023-12-31"}

    def test_returns_new_view(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())
        new_view = view.between("2010-01-01", "2023-12-31")

        assert new_view is not view

    def test_original_view_unchanged(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())
        view.between("2010-01-01", "2023-12-31")

        assert view.time_filter is None

    def test_missing_start_raises(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())

        with pytest.raises(ValueError, match="Both 'start' and 'end'"):
            view.between(end="2023-12-31")

    def test_missing_end_raises(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())

        with pytest.raises(ValueError, match="Both 'start' and 'end'"):
            view.between(start="2010-01-01")


class TestViewBetweenYearsMode:
    def test_years_tuple_maps_to_calendar_date_range(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())
        result = view.between(years=(2015, 2021))
        assert result.time_filter == {"start": "2015-01-01", "end": "2021-12-31"}

    def test_single_year(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())
        result = view.between(years=2020)
        assert result.time_filter == {"start": "2020-01-01", "end": "2020-12-31"}

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"start": "2010-01-01", "end": "2011-12-31"},
            {"season": Season.KHARIF},
            {"year": 2020},
        ],
    )
    def test_years_is_exclusive(self, entity_cls: Any, kwargs: dict[str, Any]) -> None:
        view = _make_view(entity_cls())
        with pytest.raises(ValueError, match="'years' cannot be combined"):
            view.between(years=(2015, 2021), **kwargs)

    @pytest.mark.parametrize(
        "bad", [(2021, 2015), "2020", (2015,), (2015.0, 2016), True]
    )
    def test_invalid_years_raise(self, entity_cls: Any, bad: Any) -> None:
        view = _make_view(entity_cls())
        with pytest.raises(ValueError, match="'years'"):
            view.between(years=bad)

    def test_years_filters_annual_data(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001", "13_002"]})
        view = View(keys=keys, entity=entity_cls_full(), entity_name="minimalmws")
        df = view.between(years=2021).annual.df()
        assert df["year"].unique().to_list() == [2021]
        assert df.height == 2


class TestViewBetweenSeasonMode:
    def test_season_stored(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())
        result = view.between(season=Season.KHARIF)

        assert result.time_filter == {"season": "kharif"}

    def test_season_with_year_int(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())
        result = view.between(season=Season.KHARIF, year=2022)

        assert result.time_filter == {"season": "kharif", "year": 2022}

    def test_season_with_year_tuple(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())
        result = view.between(season=Season.RABI, year=(2018, 2023))

        assert result.time_filter == {"season": "rabi", "year": (2018, 2023)}

    def test_current_season_accepted(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())
        result = view.between(season=Season.CURRENT)

        assert result.time_filter == {"season": "current"}

    def test_invalid_season_name_raises(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())

        with pytest.raises(ValueError, match="must be a "):
            view.between(season="monsoon")  # type: ignore[arg-type]

    def test_current_season_with_year_raises(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())

        with pytest.raises(ValueError, match="season='current'"):
            view.between(season=Season.CURRENT, year=2022)

    def test_season_and_date_range_mixed_raises(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())

        with pytest.raises(ValueError, match="mutually exclusive"):
            view.between("2010-01-01", "2023-12-31", season=Season.KHARIF)

    def test_year_without_season_raises(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())

        with pytest.raises(
            ValueError, match="is only valid when 'season' is also provided"
        ):
            view.between(year=2022)


class TestViewAllSeasonsAccepted:
    @pytest.mark.parametrize(
        "season", [Season.KHARIF, Season.RABI, Season.ZAID, Season.CURRENT]
    )
    def test_valid_season_names(self, entity_cls: Any, season: Any) -> None:
        view = _make_view(entity_cls())
        result = view.between(season=season)

        assert result.time_filter is not None
        assert result.time_filter["season"] == season.value


class TestViewMaterialisation:
    def test_static_returns_result_with_geometry(
        self, entity_cls: Any, static_parquet: Any
    ) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        view = View(keys=keys, entity=entity_cls(), entity_name="minimalmws")

        result = view.static
        assert result.df().shape == (1, 3)

    def test_materialise_with_time_filter(
        self, entity_cls: Any, static_parquet: Any, monkeypatch: Any
    ) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        from core_lens.base.entity import BaseEntity
        from core_lens.schema.profile import SchemaProfile

        class TimeEntity(BaseEntity):
            @property
            def key_cols(self) -> list[str]:
                return ["mws_id"]

            @property
            def geometry_col(self) -> str:
                return "geometry"

            @property
            def annual_path(self) -> str:
                return str(static_parquet)

            @property
            def static_path(self) -> str:
                return str(static_parquet)

            @property
            def schema_profile(self) -> SchemaProfile:
                return SchemaProfile(
                    key_cols=["mws_id"],
                    geometry_col="geometry",
                    geometry_type="wkb",
                    annual_time_col="time",
                    sub_annual_time_col=None,
                    bbox_cols=None,
                    extra_static_cols=[],
                )

        view = View(keys=keys, entity=TimeEntity(), entity_name="minimalmws")
        view.time_filter = {"start": "2020-01-01", "end": "2020-12-31"}

        # Let's mock resolve_time_filter so we don't need a real time column in the static_parquet
        import core_lens.base.view

        def mock_resolve(*args: Any, **kwargs: Any) -> pl.Expr:
            return pl.lit(True)

        monkeypatch.setattr(core_lens.base.view, "resolve_time_filter", mock_resolve)

        from core_lens.schema.profile import Resolution

        result = view._materialise(Resolution.ANNUAL)
        assert result.df().shape == (1, 3)

    def test_annual_returns_result_without_geometry(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        view = View(keys=keys, entity=entity_cls_full(), entity_name="minimalmws")

        result = view.annual

        assert result.has_geometry is False

    def test_sub_annual_returns_result_without_geometry(
        self, entity_cls_full: Any
    ) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        view = View(keys=keys, entity=entity_cls_full(), entity_name="minimalmws")

        result = view.sub_annual

        assert result.has_geometry is False

    def test_annual_raises_when_no_annual_path(self, entity_cls: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        view = View(keys=keys, entity=entity_cls(), entity_name="minimalmws")

        with pytest.raises(AttributeError, match="no annual_path"):
            _ = view.annual

    def test_sub_annual_raises_when_no_sub_annual_path(self, entity_cls: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        view = View(keys=keys, entity=entity_cls(), entity_name="minimalmws")

        with pytest.raises(AttributeError, match="no sub_annual_path"):
            _ = view.sub_annual

    def test_spatial_join_materialises_prefixed_columns(self, entity_cls: Any) -> None:
        """Materialising a View with join_spec executes the join and
        returns columns prefixed ``{other_entity_name}_{col}``.
        """
        import pathlib
        import tempfile
        import sys
        import os

        # Import the helpers from the local conftest module.
        conftest_dir = os.path.dirname(__file__)
        if conftest_dir not in sys.path:
            sys.path.insert(0, conftest_dir)
        from conftest import _make_static_parquet, _make_entity_cls

        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "static.parquet"
            _make_static_parquet(sp)
            full_cls = _make_entity_cls(sp)
            full_entity = full_cls()
            keys = full_entity._index.select(full_entity.key_cols)
            view = View(
                keys=keys,
                entity=full_entity,
                entity_name="minimalmws",
                join_spec={"other": full_entity, "agg": {"district": "count"}},
            )
            result = view.static
        # Should have a column named "minimalmws_district" (self-join).
        joined_cols = [c for c in result.df().columns if c.startswith("minimalmws_")]
        assert joined_cols, f"No prefixed join columns found: {result.df().columns}"

    def test_join_spec_preserved_across_between(self, entity_cls: Any) -> None:
        join_spec = {"other": entity_cls(), "agg": {"district": "count"}}
        keys = pl.DataFrame({"mws_id": []}, schema={"mws_id": pl.String})
        view = View(
            keys=keys,
            entity=entity_cls(),
            entity_name="minimalmws",
            join_spec=join_spec,
        )
        new_view = view.between("2020-01-01", "2022-12-31")

        assert new_view.join_spec == join_spec

    def test_spatial_join_raises_if_already_joined(self, entity_cls: Any) -> None:
        join_spec = {"other": entity_cls(), "agg": {"district": "count"}}
        view = View(
            keys=pl.DataFrame({"mws_id": []}, schema={"mws_id": pl.String}),
            entity=entity_cls(),
            entity_name="minimalmws",
            join_spec=join_spec,
        )
        with pytest.raises(ValueError, match="already has a pending spatial_join"):
            view.spatial_join(entity_cls(), {"district": "count"})

    def test_spatial_join_accepts_view_as_other(self, entity_cls: Any) -> None:
        """Passing a View as `other` (e.g. aoi.waterbody) should unwrap to the
        underlying entity so that materialisation can call .schema_profile on it.

        Regression test for: AttributeError: 'View' object has no attribute
        'schema_profile' raised inside execute_spatial_join when AoI attributes
        (which return Views) were passed directly to spatial_join.
        """
        entity = entity_cls()
        other_entity = entity_cls()
        # Wrap the secondary entity in a View, mimicking what AoI.__getattr__ returns.
        other_view = View(
            keys=pl.DataFrame({"mws_id": []}, schema={"mws_id": pl.String}),
            entity=other_entity,
            entity_name="otherw",
        )

        view = View(
            keys=pl.DataFrame({"mws_id": []}, schema={"mws_id": pl.String}),
            entity=entity,
            entity_name="minimalmws",
        )
        joined = view.spatial_join(other_view, {"district": "count"})

        # The join_spec must store the unwrapped BaseEntity, not the View.
        assert joined.join_spec is not None
        assert joined.join_spec["other"] is other_entity
        assert not isinstance(joined.join_spec["other"], View)

    def test_spatial_join_view_other_materialises(self, entity_cls: Any) -> None:
        """Materialising a View whose join `other` was supplied as a View should
        produce the same prefixed columns as passing a bare entity directly.
        """
        import pathlib
        import tempfile
        import sys
        import os

        conftest_dir = os.path.dirname(__file__)
        if conftest_dir not in sys.path:
            sys.path.insert(0, conftest_dir)
        from conftest import _make_static_parquet, _make_entity_cls

        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "static.parquet"
            _make_static_parquet(sp)
            full_cls = _make_entity_cls(sp)
            full_entity = full_cls()
            keys = full_entity._index.select(full_entity.key_cols)

            # Build the secondary entity wrapped in a View — the pattern from aoi.X
            other_view = View(
                keys=keys,
                entity=full_entity,
                entity_name="minimalmws",
            )

            view = View(
                keys=keys,
                entity=full_entity,
                entity_name="minimalmws",
                join_spec={"other": other_view, "agg": {"district": "count"}},
            )
            result = view.static

        joined_cols = [c for c in result.df().columns if c.startswith("minimalmws_")]
        assert joined_cols, (
            f"Expected prefixed join columns but got: {result.df().columns}"
        )

    def test_spatial_join_fetches_geometry_if_missing(
        self, entity_cls_full: Any
    ) -> None:
        import sys
        import os

        conftest_dir = os.path.dirname(__file__)
        if conftest_dir not in sys.path:
            sys.path.insert(0, conftest_dir)
        from conftest import (
            _make_static_parquet,
            _make_annual_parquet,
            _make_entity_cls,
        )
        import tempfile
        import pathlib

        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "static.parquet"
            ap = pathlib.Path(td) / "annual.parquet"
            _make_static_parquet(sp)
            _make_annual_parquet(ap)
            full_cls = _make_entity_cls(sp, annual=ap)
            full_entity = full_cls()
            keys = full_entity._index.select(full_entity.key_cols)

            view = View(
                keys=keys,
                entity=full_entity,
                entity_name="minimalmws",
                join_spec={"other": full_entity, "agg": {"district": "count"}},
            )
            # Annual does not have geometry natively, so it must fetch it
            result = view.annual

            joined_cols = [
                c for c in result.df().columns if c.startswith("minimalmws_")
            ]
            assert joined_cols

    def test_spatial_join_annual_keeps_rows(self, entity_cls_full: Any) -> None:
        entity = entity_cls_full()
        keys = entity._index.select(entity.key_cols)
        plain = View(keys=keys, entity=entity, entity_name="minimalmws").annual.df()
        joined = (
            View(keys=keys, entity=entity, entity_name="minimalmws")
            .spatial_join(entity, {"district": "count"})
            .annual.df()
        )
        assert joined.height == plain.height == 3
        assert (
            joined.select("mws_id", "year")
            .sort("mws_id", "year")
            .equals(plain.select("mws_id", "year").sort("mws_id", "year"))
        )
        assert joined["minimalmws_district"].to_list() == [2, 2, 2]
        assert entity.geometry_col not in joined.columns

    def test_is_year_col_exception(
        self, entity_cls_full: Any, monkeypatch: Any
    ) -> None:
        # Cause an exception inside pl.read_parquet_schema in _materialise
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        view = View(keys=keys, entity=entity_cls_full(), entity_name="minimalmws")

        def mock_schema(*args: Any, **kwargs: Any) -> Any:
            raise Exception("Force exception")

        monkeypatch.setattr(pl, "read_parquet_schema", mock_schema)
        res = view.annual
        # It should fallback gracefully and return data (if pl.scan_parquet works without schema)
        # But wait, scan_parquet doesn't need schema, so it should load.
        assert res is not None


class TestSubAnnualTemporalColumns:
    """Materialising a sub_annual View must inject all temporal grouping columns."""

    def test_year_column_added(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        assert "year" in result.columns

    def test_month_column_added(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        assert "month" in result.columns

    def test_year_month_column_added(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        assert "year_month" in result.columns

    def test_season_column_added(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        assert "season" in result.columns

    def test_season_year_column_added(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        assert "season_year" in result.columns

    def test_year_values_correct(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        # conftest writes sub_annual_date = [2022-01-01, 2022-01-15] for mws_id 13_001
        assert result.df()["year"].to_list() == [2022, 2022]

    def test_year_month_format(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        assert result.df()["year_month"].to_list() == ["2022-01", "2022-01"]

    def test_season_label_is_string(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        for label in result.df()["season"].to_list():
            assert isinstance(label, str)
            assert label in {"kharif", "rabi", "zaid"}

    def test_season_year_format(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        for label in result.df()["season_year"].to_list():
            # e.g. "rabi_2022"
            parts = label.rsplit("_", 1)
            assert len(parts) == 2
            assert parts[0] in {"kharif", "rabi", "zaid"}
            assert parts[1].isdigit()

    def test_existing_year_col_not_overwritten(self, tmp_path: Any) -> None:
        """If entity already supplies a 'year' column it must be preserved."""
        import datetime
        from core_lens.base.entity import BaseEntity
        from core_lens.schema.profile import SchemaProfile
        import shapely.geometry as sgeom
        import shapely.wkb as swkb

        wkb_bytes = swkb.dumps(sgeom.box(73.0, 15.0, 74.0, 16.0))
        static_path = tmp_path / "static.parquet"
        pl.DataFrame({"mws_id": ["x"], "geometry": [wkb_bytes]}).write_parquet(
            static_path
        )

        fn_path = tmp_path / "sub_annual.parquet"
        pl.DataFrame(
            {
                "mws_id": ["x"],
                "sub_annual_date": [datetime.date(2022, 1, 1)],
                "year": [9999],  # pre-existing — must survive unchanged
                "ndvi": [0.5],
            }
        ).write_parquet(fn_path)

        _static = str(static_path)
        _fn = str(fn_path)
        _profile = SchemaProfile(
            key_cols=["mws_id"],
            geometry_col="geometry",
            geometry_type="wkb",
            annual_time_col=None,
            sub_annual_time_col="sub_annual_date",
            bbox_cols=None,
        )

        class _TestEntity(BaseEntity):
            @property
            def key_cols(self) -> list[str]:
                return ["mws_id"]

            @property
            def geometry_col(self) -> str:
                return "geometry"

            @property
            def static_path(self) -> str:
                return _static

            @property
            def sub_annual_path(self) -> str | None:
                return _fn

            @property
            def schema_profile(self) -> SchemaProfile:
                return _profile

        keys = pl.DataFrame({"mws_id": ["x"]})
        result = View(keys=keys, entity=_TestEntity(), entity_name="test").sub_annual
        assert result.df()["year"].to_list() == [9999]


class TestAggregateBySeasonIntegration:
    """aggregate(by=...) must group correctly on sub_annual temporal columns."""

    def test_aggregate_by_year_groups_correctly(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        # both rows are 2022-01-xx → mean of [0.42, 0.47]
        agg = result.aggregate(pl.mean("ndvi"), by="year")
        df = agg.df()
        assert "year" in df.columns
        assert len(df) == 1
        assert df["year"].to_list() == [2022]

    def test_aggregate_by_month_groups_correctly(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        agg = result.aggregate(pl.mean("ndvi"), by="month")
        assert "month" in agg.df().columns
        assert len(agg.df()) == 1

    def test_aggregate_by_season_returns_valid_labels(
        self, entity_cls_full: Any
    ) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        agg = result.aggregate(pl.mean("ndvi"), by="season")
        df = agg.df()
        assert "season" in df.columns
        for s in df["season"].to_list():
            assert s in {"kharif", "rabi", "zaid"}

    def test_aggregate_by_season_year_returns_valid_labels(
        self, entity_cls_full: Any
    ) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        agg = result.aggregate(pl.mean("ndvi"), by="season_year")
        df = agg.df()
        assert "season_year" in df.columns
        for s in df["season_year"].to_list():
            parts = s.rsplit("_", 1)
            assert parts[0] in {"kharif", "rabi", "zaid"}

    def test_aggregate_by_year_month_groups_correctly(
        self, entity_cls_full: Any
    ) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        agg = result.aggregate(pl.mean("ndvi"), by="year_month")
        assert "year_month" in agg.df().columns
        assert agg.df()["year_month"].to_list() == ["2022-01"]

    def test_aggregate_ndvi_mean_value(self, entity_cls_full: Any) -> None:
        """Mean of 0.42 and 0.47 → 0.445."""
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").sub_annual
        agg = result.aggregate(pl.mean("ndvi"), by="year")
        import math

        assert math.isclose(agg.df()["ndvi"].to_list()[0], 0.445, rel_tol=1e-6)

    def test_derive_then_aggregate(self, entity_cls_full: Any) -> None:
        """derive() then aggregate() full pipeline."""
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = (
            View(keys=keys, entity=entity_cls_full(), entity_name="mws")
            .sub_annual.derive("ndvi_pct", pl.col("ndvi") * 100)
            .aggregate(pl.mean("ndvi_pct"), by="year")
        )
        assert "ndvi_pct" in result.df().columns
        assert "year" in result.df().columns


class TestWithGeometryJoin:
    """with_geometry() on a non-static Result must join the geometry column."""

    def test_with_geometry_sets_flag(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").annual
        assert result.has_geometry is False
        with_geom = result.with_geometry()
        assert with_geom.has_geometry is True

    def test_with_geometry_adds_geometry_col(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").annual
        with_geom = result.with_geometry()
        assert entity_cls_full().geometry_col in with_geom.columns

    def test_with_geometry_row_count_preserved(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").annual
        with_geom = result.with_geometry()
        assert len(with_geom.df()) == len(result.df())

    def test_with_geometry_original_unchanged(self, entity_cls_full: Any) -> None:
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = View(keys=keys, entity=entity_cls_full(), entity_name="mws").annual
        result.with_geometry()
        assert result.has_geometry is False

    def test_derive_with_geometry_chain(self, entity_cls_full: Any) -> None:
        """derive() → with_geometry() chain must work end-to-end."""
        keys = pl.DataFrame({"mws_id": ["13_001"]})
        result = (
            View(keys=keys, entity=entity_cls_full(), entity_name="mws")
            .annual.derive("ndvi_sq", pl.col("ndvi_mean") ** 2)
            .with_geometry()
        )
        assert "ndvi_sq" in result.columns
        assert result.has_geometry is True


class TestViewSpatialFilter:
    def test_spatial_filter_missing_args(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())
        with pytest.raises(ValueError, match="requires either 'geometry' or 'bbox'"):
            view.spatial_filter()

    def test_spatial_filter_with_bbox(self, entity_cls_full: Any) -> None:
        view = _make_view(entity_cls_full())
        # mock keys
        view.keys = pl.LazyFrame({"mws_id": ["13_001"]})
        # index is already built in entity mock if accessed
        result = view.spatial_filter(bbox=(0.0, 0.0, 1.0, 1.0))
        assert isinstance(result, View)
        assert result.keys.collect(engine="in-memory").height >= 0

    def test_spatial_filter_with_geometry(self, entity_cls_full: Any) -> None:
        import shapely.geometry as sgeom

        view = _make_view(entity_cls_full())
        view.keys = pl.LazyFrame({"mws_id": ["13_001"]})
        result = view.spatial_filter(geometry=sgeom.Point(0, 0))
        assert isinstance(result, View)


class TestSeasonWindowsMetadata:
    """A6: results record the season windows that shaped them."""

    @staticmethod
    def _view(entity: Any, **kw: Any) -> View:
        return View(
            keys=pl.DataFrame({"mws_id": ["13_001", "13_002"]}),
            entity=entity,
            entity_name="minimalmws",
            **kw,
        )

    def test_sub_annual_records_default_windows(self, entity_cls_full: Any) -> None:
        md = self._view(entity_cls_full()).sub_annual.metadata
        assert md["season_windows"] == {
            "kharif": ("07-01", "10-31"),
            "rabi": ("11-01", "03-31"),
            "zaid": ("04-01", "06-30"),
        }
        assert md["season_windows_default"] is True

    def test_custom_windows_recorded(self, entity_cls_full: Any) -> None:
        from core_lens.aoi import SeasonConfig

        cfg = SeasonConfig(
            kharif=("06-01", "10-15"), rabi=("10-16", "02-28"), zaid=("03-01", "05-31")
        )
        md = self._view(entity_cls_full(), season_config=cfg).sub_annual.metadata
        assert md["season_windows"]["kharif"] == ("06-01", "10-15")
        assert md["season_windows_default"] is False

    def test_annual_without_season_filter_has_none(self, entity_cls_full: Any) -> None:
        assert "season_windows" not in self._view(entity_cls_full()).annual.metadata
        assert "season_windows" not in self._view(entity_cls_full()).static.metadata

    def test_annual_with_season_filter_records(self, entity_cls_full: Any) -> None:
        view = self._view(entity_cls_full()).between(season=Season.KHARIF)
        assert "season_windows" in view.annual.metadata

    def test_carried_through_derive_aggregate_and_stats(
        self, entity_cls_full: Any
    ) -> None:
        res = self._view(entity_cls_full()).sub_annual
        value_col = next(
            c
            for c in res.columns
            if c not in ("mws_id", "sub_annual_date")
            and res.schema[c].is_numeric()
            and c != "year"
        )
        agg = res.derive("x", pl.col(value_col) * 2).aggregate(
            pl.mean("x"), by="season"
        )
        assert "season_windows" in agg.metadata
        out = res.stats.describe([value_col])
        assert out.metadata["season_windows_default"] is True

    def test_from_frame_starts_clean(self, entity_cls_full: Any) -> None:
        from core_lens.base.result import Result

        res = self._view(entity_cls_full()).sub_annual
        assert "season_windows" not in Result.from_frame(res.df(), like=res).metadata


class TestViewResultOnlyMembers:
    @pytest.mark.parametrize(
        "name", ["stats", "plot", "df", "collect", "gdf", "aggregate", "with_static"]
    )
    def test_raises_not_materialised(self, entity_cls_full: Any, name: str) -> None:
        from core_lens import NotMaterialisedError

        view = _make_view(entity_cls_full())

        with pytest.raises(NotMaterialisedError, match=rf"view\.annual\.{name}"):
            getattr(view, name)

    def test_lists_only_resolutions_the_entity_has(self, entity_cls: Any) -> None:
        from core_lens import NotMaterialisedError

        view = _make_view(entity_cls())

        with pytest.raises(NotMaterialisedError) as exc:
            view.stats
        assert exc.value.resolutions == ["static"]
        assert "view.static.stats" in str(exc.value)

    def test_is_an_attribute_error(self, entity_cls: Any) -> None:
        view = _make_view(entity_cls())

        assert not hasattr(view, "stats")
        assert getattr(view, "df", None) is None

    def test_real_view_members_still_work(self, entity_cls_full: Any) -> None:
        view = _make_view(entity_cls_full())

        assert isinstance(view.between("2010-01-01", "2020-12-31"), View)
