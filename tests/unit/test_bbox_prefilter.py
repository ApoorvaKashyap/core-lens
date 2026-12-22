"""Key lookups on spatially sorted static files prune row groups by bbox."""

import os
import pathlib
import re
import subprocess
import sys
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely

from core_lens.schema.profile import SchemaProfile
from core_lens.utils.spatial import (
    bbox_predicate,
    execute_spatial_join,
    scan_geometry_for_keys,
)

BBOX = ("bbox.xmin", "bbox.ymin", "bbox.xmax", "bbox.ymax")
N, GROUP = 2000, 100  # 20 row groups, sorted along x


class _Entity:
    key_cols = ["eid"]

    def __init__(self, path: pathlib.Path) -> None:
        self.static_path = str(path)
        self.annual_path = None
        self.sub_annual_path = None
        self._storage_options: dict[str, Any] = {}
        self.schema_profile = SchemaProfile(
            key_cols=["eid"],
            geometry_col="geom",
            geometry_type="wkb",
            annual_time_col=None,
            sub_annual_time_col=None,
            bbox_cols=BBOX,
        )
        self._index = pl.DataFrame(
            {
                "eid": np.arange(N),
                "minx": np.arange(N, dtype=float),
                "miny": np.zeros(N),
                "maxx": np.arange(N, dtype=float) + 0.5,
                "maxy": np.ones(N),
            }
        )

    def _resolve(self, path: str) -> str:
        return path


@pytest.fixture()
def entity(tmp_path: pathlib.Path) -> _Entity:
    x = np.arange(N, dtype=float)
    boxes = [shapely.box(v, 0, v + 0.5, 1).wkb for v in x]
    bbox = pa.StructArray.from_arrays(
        [x, np.zeros(N), x + 0.5, np.ones(N)],
        names=["xmin", "ymin", "xmax", "ymax"],
    )
    path = tmp_path / "static.parquet"
    pq.write_table(  # type: ignore[no-untyped-call]
        pa.table({"eid": np.arange(N), "geom": boxes, "bbox": bbox}),
        path,
        row_group_size=GROUP,
    )
    return _Entity(path)


def test_predicate_is_none_without_bbox_cols_or_rows() -> None:
    bounds = pl.DataFrame({"minx": [0.0], "miny": [0.0], "maxx": [1.0], "maxy": [1.0]})
    assert bbox_predicate(None, bounds) is None
    assert bbox_predicate(BBOX, bounds.clear()) is None


def test_predicate_keeps_overlapping_boxes() -> None:
    bounds = pl.DataFrame(
        {"minx": [10.0], "miny": [0.0], "maxx": [12.0], "maxy": [1.0]}
    )
    pred = bbox_predicate(BBOX, bounds)
    assert pred is not None
    rows = pl.DataFrame(
        {
            "bbox": [
                {"xmin": 9.0, "ymin": 0.0, "xmax": 9.5, "ymax": 1.0},  # left of it
                {"xmin": 9.5, "ymin": 0.0, "xmax": 10.0, "ymax": 1.0},  # touches
                {"xmin": 11.0, "ymin": 0.0, "xmax": 11.5, "ymax": 1.0},  # inside
                {"xmin": 12.5, "ymin": 0.0, "xmax": 13.0, "ymax": 1.0},  # right of it
                {"xmin": 11.0, "ymin": 5.0, "xmax": 11.5, "ymax": 6.0},  # above it
            ]
        }
    )
    assert rows.select(pred).to_series().to_list() == [False, True, True, False, False]


def test_geometry_for_keys_matches_a_plain_semi_join(entity: _Entity) -> None:
    keys = pl.DataFrame({"eid": [5, 6, 7, 1500]})
    got = scan_geometry_for_keys(entity, keys).collect().sort("eid")
    assert got["eid"].to_list() == [5, 6, 7, 1500]
    assert got["geom"][0] == shapely.box(5, 0, 5.5, 1).wkb


def test_geometry_for_keys_skips_row_groups(entity: _Entity) -> None:
    # Polars reads POLARS_VERBOSE at start-up, so measure in a fresh process.
    code = (
        "import polars as pl, sys\n"
        "from core_lens.utils.spatial import scan_geometry_for_keys\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "from test_bbox_prefilter import _Entity\n"
        "scan_geometry_for_keys(_Entity(sys.argv[1]), pl.DataFrame({'eid': [5, 6, 7]})).collect()\n"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            entity.static_path,
            str(pathlib.Path(__file__).parent),
        ],
        env={**os.environ, "POLARS_VERBOSE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"reading (\d+) / (\d+) row groups", proc.stderr)
    assert m is not None, proc.stderr[-500:]
    assert (int(m[1]), int(m[2])) == (1, N // GROUP)


def test_spatial_join_with_bbox_prefilter(entity: _Entity) -> None:
    primary = pl.DataFrame(
        {"pid": ["a"], "geom": [shapely.box(10, 0, 13, 1).wkb]},
        schema={"pid": pl.String, "geom": pl.Binary},
    )
    out = execute_spatial_join(
        primary,
        ["pid"],
        "geom",
        "wkb",
        entity,
        agg={"count": "count"},
        other_entity_name="o",
    )
    assert out["o_count"][0] == 4  # boxes at x = 10, 11, 12, 13 (13 touches)
