"""similarity() reads annual features only for the result's entities and their basins."""

import pathlib
from typing import Any

import polars as pl

from core_lens.base.result import Result
from core_lens.schema.profile import Resolution

from conftest import _make_entity_cls


def test_annual_feature_read_skips_other_basins(tmp_path: pathlib.Path) -> None:
    ids = {"A": ["a1", "a2", "a3"], "B": ["b1", "b2"]}
    rows = [(b, i) for b, xs in ids.items() for i in xs]
    static = tmp_path / "static.parquet"
    pl.DataFrame(
        {
            "mws_id": [i for _, i in rows],
            "district": ["d"] * len(rows),
            "geometry": [b"\x00"] * len(rows),
            "ba_name": [b for b, _ in rows],
        }
    ).write_parquet(static)
    annual = tmp_path / "annual"
    for basin, xs in ids.items():
        part = annual / f"ba_name={basin}"
        part.mkdir(parents=True)
        pl.DataFrame(
            {
                "mws_id": xs,
                "year": [2021] * len(xs),
                "ndvi_mean": [float(i) for i in range(len(xs))],
            }
        ).write_parquet(part / "0.parquet")
    # Basin B is unreadable: the query works only if it is never scanned.
    (annual / "ba_name=B" / "0.parquet").write_bytes(b"not parquet")

    entity = _make_entity_cls(static, annual)()
    result = Result(
        data=pl.DataFrame({"mws_id": ids["A"], "slope": [1.0, 2.0, 4.0]}),
        resolution=Resolution.STATIC,
        has_geometry=False,
        key_cols=["mws_id"],
        entity_name="mws",
        entity=entity,
    )
    out: Any = result.stats.similarity(
        target="a1",
        columns={"slope": None, "ndvi_mean": ("annual", {"year": 2021})},
    ).df()
    assert set(out["mws_id"]) <= set(ids["A"])
    assert "similarity_score" in out.columns
