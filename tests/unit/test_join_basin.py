"""spatial_join reads temporal columns only from the basins of the candidates."""

import pathlib

import polars as pl
import shapely

from core_lens.utils.spatial import execute_spatial_join
from core_lens.schema.profile import SchemaProfile


def test_annual_join_skips_other_basins(tmp_path: pathlib.Path) -> None:
    ids = {"A": [1, 2], "B": [3, 4]}
    rows = [(b, i) for b, xs in ids.items() for i in xs]
    static = tmp_path / "static.parquet"
    pl.DataFrame(
        {
            "oid": [i for _, i in rows],
            "ba_name": [b for b, _ in rows],
            "geom": [shapely.box(i, 0, i + 0.5, 1).wkb for _, i in rows],
        }
    ).write_parquet(static)
    annual = tmp_path / "annual"
    for basin, xs in ids.items():
        part = annual / f"ba_name={basin}"
        part.mkdir(parents=True)
        pl.DataFrame(
            {"oid": xs, "year": [2020] * len(xs), "v": [1.0, 3.0]}
        ).write_parquet(part / "0.parquet")
    (annual / "ba_name=B" / "0.parquet").write_bytes(b"not parquet")

    class Other:
        static_path = str(static)
        annual_path = str(annual)
        sub_annual_path = None
        key_cols = ["oid"]
        schema_profile = SchemaProfile(
            key_cols=["oid"],
            geometry_col="geom",
            geometry_type="wkb",
            annual_time_col="year",
            sub_annual_time_col=None,
            bbox_cols=None,
        )

        def _resolve(self, path: str) -> str:
            return path

    primary = pl.DataFrame(
        {"pid": ["p"], "geom": [shapely.box(0.9, 0, 2.6, 1).wkb]},
        schema={"pid": pl.String, "geom": pl.Binary},
    )
    # Scoped to basin A's waterbodies (oid 1 and 2); basin B must not be read.
    out = execute_spatial_join(
        primary,
        ["pid"],
        "geom",
        "wkb",
        Other(),
        agg={"v": ("mean", "annual")},
        other_entity_name="o",
        other_keys=pl.DataFrame({"oid": [1, 2]}),
    )
    assert out["o_v"][0] == 2.0
