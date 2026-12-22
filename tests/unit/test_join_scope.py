"""spatial_join keeps the other View's scope and joins temporal columns per year."""

import pathlib
from typing import Any

import polars as pl
import pytest

from core_lens.base.view import View
from core_lens.schema.profile import SchemaProfile
from core_lens.utils.spatial import execute_spatial_join

SQUARE = "POLYGON (({x} 0, {x2} 0, {x2} 1, {x} 1, {x} 0))"


def _other(tmp_path: pathlib.Path, *, annual: bool = False) -> Any:
    """Three unit squares side by side, ids 1-3, one value each (static ``val``)."""
    static = tmp_path / "other.parquet"
    pl.DataFrame(
        {
            "oid": [1, 2, 3],
            "val": [10.0, 20.0, 30.0],
            "geom": [SQUARE.format(x=i, x2=i + 1) for i in range(3)],
        }
    ).write_parquet(static)
    annual_path = tmp_path / "other_annual.parquet"
    pl.DataFrame(
        {
            "oid": [1, 1, 2, 2, 3, 3],
            "year": [2020, 2021] * 3,
            "ndvi": [1.0, 2.0, 3.0, 4.0, 5.0, 60.0],
        }
    ).write_parquet(annual_path)

    class Other:
        static_path = str(static)
        sub_annual_path: str | None = None
        key_cols = ["oid"]
        schema_profile = SchemaProfile(
            key_cols=["oid"],
            geometry_col="geom",
            geometry_type="wkt",
            annual_time_col="year" if annual else None,
            sub_annual_time_col=None,
            bbox_cols=None,
        )

        def __init__(self) -> None:
            self.annual_path = str(annual_path) if annual else None

        def _resolve(self, path: str) -> str:
            return path

    return Other()


def _primary(years: list[int] | None = None) -> pl.DataFrame:
    geom = "POLYGON ((0 0, 3 0, 3 1, 0 1, 0 0))"
    if years is None:
        return pl.DataFrame({"pid": ["a"], "geom": [geom]})
    return pl.DataFrame(
        {"pid": ["a"] * len(years), "year": years, "geom": [geom] * len(years)}
    )


class TestOtherScope:
    def test_other_keys_restrict_candidates(self, tmp_path: pathlib.Path) -> None:
        other = _other(tmp_path)
        agg: dict[str, str | tuple[str, str]] = {"count": "count", "val": "mean"}
        everything = execute_spatial_join(
            _primary(), ["pid"], "geom", "wkt", other, agg, "o"
        )
        scoped = execute_spatial_join(
            _primary(),
            ["pid"],
            "geom",
            "wkt",
            other,
            agg,
            "o",
            other_keys=pl.DataFrame({"oid": [1, 2]}).lazy(),
        )
        assert everything["o_count"][0] == 3
        assert scoped["o_count"][0] == 2
        assert scoped["o_val"][0] == 15.0

    def test_empty_scope_gives_null(self, tmp_path: pathlib.Path) -> None:
        out = execute_spatial_join(
            _primary(),
            ["pid"],
            "geom",
            "wkt",
            _other(tmp_path),
            agg={"count": "count"},
            other_entity_name="o",
            other_keys=pl.DataFrame({"oid": []}, schema={"oid": pl.Int64}),
        )
        assert out["o_count"][0] is None

    def test_view_other_keeps_its_keys(self, entity_cls: Any) -> None:
        entity = entity_cls()
        primary = View(
            keys=entity._index.select(entity.key_cols),
            entity=entity,
            entity_name="minimalmws",
        )
        scoped = View(
            keys=pl.DataFrame({"mws_id": ["13_001"]}),
            entity=entity,
            entity_name="minimalmws",
        )
        every = primary.spatial_join(entity, {"count": "count"}).static.df()
        only = primary.spatial_join(scoped, {"count": "count"}).static.df()
        assert set(every["minimalmws_count"]) == {2}
        assert set(only["minimalmws_count"]) == {1}


class TestPerYearJoin:
    def _run(self, tmp_path: pathlib.Path, **kw: Any) -> pl.DataFrame:
        return execute_spatial_join(
            _primary([2020, 2021]),
            ["pid"],
            "geom",
            "wkt",
            _other(tmp_path, annual=True),
            agg={"ndvi": ("mean", "annual"), "count": "count"},
            other_entity_name="o",
            **kw,
        ).sort("year")

    def test_values_follow_the_year(self, tmp_path: pathlib.Path) -> None:
        out = self._run(tmp_path, time_resolution="annual", primary_time_col="year")
        assert out.height == 2
        assert out["o_ndvi"].to_list() == [pytest.approx(3.0), pytest.approx(22.0)]
        assert out["o_count"].to_list() == [3, 3]

    def test_without_time_info_collapses_years(self, tmp_path: pathlib.Path) -> None:
        out = self._run(tmp_path)
        assert out["o_ndvi"].n_unique() == 1
        assert out["o_ndvi"][0] == pytest.approx(12.5)

    def test_year_missing_for_every_other_is_null(self, tmp_path: pathlib.Path) -> None:
        out = execute_spatial_join(
            _primary([2020, 1999]),
            ["pid"],
            "geom",
            "wkt",
            _other(tmp_path, annual=True),
            agg={"ndvi": ("max", "annual")},
            other_entity_name="o",
            time_resolution="annual",
            primary_time_col="year",
        ).sort("year")
        assert out.filter(pl.col("year") == 1999)["o_ndvi"][0] is None
        assert out.filter(pl.col("year") == 2020)["o_ndvi"][0] == 5.0
