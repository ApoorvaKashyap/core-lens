"""Temporal reads scan only the basin partitions that hold the requested keys."""

import pathlib
from typing import Any

import polars as pl
import pytest

from core_lens.base.view import View
from core_lens.places import basin_partition_filter

from conftest import _make_entity_cls

IDS = {"A": ["a1", "a2"], "B": ["b1", "b2"], "C": ["c1", "c2"]}


def _write(
    root: pathlib.Path, *, static_basin_col: str | None = "ba_name"
) -> tuple[pathlib.Path, pathlib.Path]:
    rows = [(basin, i) for basin, ids in IDS.items() for i in ids]
    static = pl.DataFrame(
        {
            "mws_id": [i for _, i in rows],
            "district": ["d"] * len(rows),
            "geometry": [b"\x00"] * len(rows),
        }
    )
    if static_basin_col:
        static = static.with_columns(pl.Series(static_basin_col, [b for b, _ in rows]))
    static_path = root / "static.parquet"
    static.write_parquet(static_path)
    annual = root / "annual"
    for basin, ids in IDS.items():
        part = annual / f"ba_name={basin}"
        part.mkdir(parents=True)
        pl.DataFrame(
            {
                "mws_id": ids * 2,
                "year": [2020, 2020, 2021, 2021],
                "ndvi": [1.0, 2.0, 3.0, 4.0],
            }
        ).write_parquet(part / "0.parquet")
    return static_path, annual


@pytest.fixture()
def paths(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    return _write(tmp_path)


def test_filter_names_the_basins_of_the_keys(paths: Any) -> None:
    static, annual = paths
    expr = basin_partition_filter(
        str(static), str(annual), ["mws_id"], pl.DataFrame({"mws_id": ["a1", "c2"]})
    )
    assert expr is not None
    basins = pl.DataFrame({"ba_name": ["A", "B", "C"]}).filter(expr)["ba_name"]
    assert basins.to_list() == ["A", "C"]


def test_no_filter_without_a_basin_column(tmp_path: pathlib.Path) -> None:
    static, annual = _write(tmp_path, static_basin_col=None)
    assert (
        basin_partition_filter(
            str(static), str(annual), ["mws_id"], pl.DataFrame({"mws_id": ["a1"]})
        )
        is None
    )


def test_no_filter_for_empty_keys(paths: Any) -> None:
    static, annual = paths
    empty = pl.DataFrame({"mws_id": []}, schema={"mws_id": pl.String})
    assert basin_partition_filter(str(static), str(annual), ["mws_id"], empty) is None


def test_annual_result_is_unchanged_by_pruning(paths: Any) -> None:
    static, annual = paths
    entity = _make_entity_cls(static, annual)()
    view = View(
        keys=pl.DataFrame({"mws_id": ["a1", "c2"]}), entity=entity, entity_name="mws"
    )
    out = view.annual.df().sort("mws_id", "year")
    assert out["mws_id"].to_list() == ["a1", "a1", "c2", "c2"]
    assert out["ndvi"].to_list() == [1.0, 3.0, 2.0, 4.0]


def test_only_the_needed_partitions_are_read(paths: Any) -> None:
    static, annual = paths
    # Make the other basins unreadable: the query succeeds only if they are skipped.
    for basin in ("B", "C"):
        (annual / f"ba_name={basin}" / "0.parquet").write_bytes(b"not parquet")
    entity = _make_entity_cls(static, annual)()
    view = View(
        keys=pl.DataFrame({"mws_id": ["a1", "a2"]}), entity=entity, entity_name="mws"
    )
    assert view.annual.df().height == 4
