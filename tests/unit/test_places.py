"""Tests for place discovery and lenient place matching (``core_lens.places``)."""

from __future__ import annotations

import pathlib
import warnings
from typing import Any

import polars as pl
import pytest
import shapely
import shapely.geometry as sgeom
import shapely.wkb as swkb

from core_lens import AoI, PlaceNotFoundError
from core_lens.base.entity import BaseEntity
from core_lens.places import match_place, place_columns

_ROWS = [
    # mws_id, state, district, tehsil, ba_name, x
    ("1", "Maharashtra", "Nashik", "Igatpuri", "Godavari", 0),
    ("2", "Maharashtra", "Nashik", "Sinnar", "Godavari", 1),
    ("3", "Maharashtra", "Pune", "Haveli", "Krishna", 2),
    ("4", "Karnataka", "Belagavi", "Athani", "Krishna", 3),
]


@pytest.fixture()
def place_entity_cls(tmp_path: pathlib.Path) -> type[BaseEntity]:
    path = tmp_path / "places_static.parquet"
    pl.DataFrame(
        {
            "mws_id": [r[0] for r in _ROWS],
            "state": [r[1] for r in _ROWS],
            "district": [r[2] for r in _ROWS],
            "tehsil": [r[3] for r in _ROWS],
            "ba_name": [r[4] for r in _ROWS],
            "geometry": [swkb.dumps(sgeom.box(r[5], 0, r[5] + 1, 1)) for r in _ROWS],
        }
    ).write_parquet(path)
    static = str(path)

    class PlaceMWSEntity(BaseEntity):
        @property
        def key_cols(self) -> list[str]:
            return ["mws_id"]

        @property
        def geometry_col(self) -> str:
            return "geometry"

        @property
        def static_path(self) -> str:
            return static

        @property
        def annual_path(self) -> str | None:
            return None

        @property
        def sub_annual_path(self) -> str | None:
            return None

    AoI.register(PlaceMWSEntity)
    return PlaceMWSEntity


def _keys(aoi: AoI) -> list[str]:
    return sorted(aoi.placemws.keys.collect()["mws_id"].to_list())


class TestMatchPlace:
    def test_exact(self) -> None:
        m = match_place("district", "Nashik", ["Nashik", "Pune"])
        assert (m.matched, m.how) == ("Nashik", "exact")

    @pytest.mark.parametrize("given", ["nashik", "NASHIK ", "  Nashik", "nashik."])
    def test_case_and_spacing(self, given: str) -> None:
        m = match_place("district", given, ["Nashik", "Pune"])
        assert (m.matched, m.how) == ("Nashik", "case")

    def test_spelling(self) -> None:
        m = match_place("district", "Nasik", ["Nashik", "Pune"])
        assert (m.matched, m.how) == ("Nashik", "fuzzy")

    def test_ambiguous_spelling_raises(self) -> None:
        with pytest.raises(PlaceNotFoundError, match="ambiguous") as exc:
            match_place("district", "Rapur", ["Raipur", "Rajpur"])
        assert set(exc.value.suggestions) == {"Raipur", "Rajpur"}

    def test_not_found_suggests(self) -> None:
        with pytest.raises(PlaceNotFoundError, match="Did you mean") as exc:
            match_place("district", "Nashk Rd", ["Nashik", "Pune"])
        assert exc.value.suggestions[0] == "Nashik"

    def test_no_similar_names(self) -> None:
        with pytest.raises(PlaceNotFoundError, match="no similar names"):
            match_place("district", "Zzzz", ["Nashik", "Pune"])


def test_place_columns_maps_basin_alias() -> None:
    assert place_columns(["state", "ba_name", "geometry"]) == {
        "state": "state",
        "basin": "ba_name",
    }


class TestAoIPlaces:
    def test_lists_places_with_counts(self, place_entity_cls: Any) -> None:
        df = AoI.places(".")
        assert df.columns == ["state", "district", "tehsil", "ba_name", "n_placemws"]
        assert df.height == 4
        assert df["n_placemws"].sum() == 4

    def test_levels(self, place_entity_cls: Any) -> None:
        df = AoI.places(".", levels=["state", "basin"])
        assert df.columns == ["state", "ba_name", "n_placemws"]
        row = df.filter(
            (pl.col("state") == "Maharashtra") & (pl.col("ba_name") == "Godavari")
        )
        assert row["n_placemws"].item() == 2

    def test_unknown_level_raises(self, place_entity_cls: Any) -> None:
        with pytest.raises(ValueError, match="Unknown place level"):
            AoI.places(".", levels=["county"])

    def test_unknown_entity_raises(self, place_entity_cls: Any) -> None:
        with pytest.raises(ValueError, match="not registered"):
            AoI.places(".", entity="forest")

    def test_nothing_registered_raises(self) -> None:
        with pytest.raises(ValueError, match="no entities are registered"):
            AoI.places(".")


class TestAoILenientBoundary:
    def test_exact_name_no_warning(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", district="Nashik")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert _keys(aoi) == ["1", "2"]
        assert [m.how for m in aoi.place_matches] == ["exact"]

    def test_lenient_name_warns_and_matches(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", district="nasik")
        with pytest.warns(UserWarning, match="read district='nasik' as 'Nashik'"):
            assert _keys(aoi) == ["1", "2"]
        (m,) = aoi.place_matches
        assert (m.column, m.given, m.matched, m.how) == (
            "district",
            "nasik",
            "Nashik",
            "fuzzy",
        )

    def test_geometry_uses_resolved_name(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", tehsil="haveli")
        with pytest.warns(UserWarning):
            assert tuple(shapely.bounds(aoi.geometry)) == (2.0, 0.0, 3.0, 1.0)

    def test_basin_alias(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", basin="krishna")
        with pytest.warns(UserWarning, match="ba_name='krishna' as 'Krishna'"):
            assert _keys(aoi) == ["3", "4"]

    def test_lower_level_matched_within_higher(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", state="Karnataka", district="Pune")
        with pytest.raises(PlaceNotFoundError, match="within state='Karnataka'"):
            aoi.placemws  # noqa: B018

    def test_list_values(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", tehsil=["igatpuri", "Sinnar"])
        with pytest.warns(UserWarning):
            assert _keys(aoi) == ["1", "2"]

    def test_non_place_kwargs_untouched(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", mws_id="3")
        assert _keys(aoi) == ["3"]
        assert aoi.place_matches == []

    def test_bbox_aoi_has_no_place_matches(self, place_entity_cls: Any) -> None:
        assert AoI(".", bbox=(0, 0, 1, 1)).place_matches == []


class TestViewWhere:
    def _keys(self, view: Any) -> list[str]:
        return sorted(view.keys.collect()["mws_id"].to_list())

    def test_exact_no_warning(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", bbox=(0, 0, 4, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert self._keys(aoi.placemws.where(district="Pune")) == ["3"]

    def test_lenient_place_warns(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", bbox=(0, 0, 4, 1))
        with pytest.warns(UserWarning, match="read district='nasik' as 'Nashik'"):
            view = aoi.placemws.where(district="nasik")
        assert self._keys(view) == ["1", "2"]

    def test_basin_alias(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", bbox=(0, 0, 4, 1))
        assert self._keys(aoi.placemws.where(basin="Godavari")) == ["1", "2"]

    def test_unknown_place_raises(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", bbox=(0, 0, 4, 1))
        with pytest.raises(PlaceNotFoundError, match="No district named 'Mumbai'"):
            aoi.placemws.where(district="Mumbai")

    def test_unknown_column_raises(self, place_entity_cls: Any) -> None:
        from core_lens.errors import UnknownColumnError

        aoi = AoI(".", bbox=(0, 0, 4, 1))
        with pytest.raises(UnknownColumnError, match="View.where") as exc:
            aoi.placemws.where(distrct="Pune")
        assert exc.value.suggestions["distrct"] == ["district"]

    def test_valid_name_outside_view_warns_empty(self, place_entity_cls: Any) -> None:
        aoi = AoI(".", district="Nashik")
        with pytest.warns(UserWarning, match="the view is empty"):
            view = aoi.placemws.where(tehsil="Haveli")
        assert self._keys(view) == []
