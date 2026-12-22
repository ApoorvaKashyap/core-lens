"""scan_with_key_filter bounds keys by range so sorted files skip row groups."""

import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from core_lens.utils.polars_utils import scan_with_key_filter

N, GROUP = 2000, 100  # 20 row groups


def _write(path: pathlib.Path, ids: list[str]) -> None:
    pq.write_table(  # type: ignore[no-untyped-call]
        pa.table({"wb_id": ids, "v": np.arange(len(ids), dtype=float)}),
        path,
        row_group_size=GROUP,
    )


def _ids() -> list[str]:
    return [f"{10_000_000 + i}" for i in range(N)]


def test_range_filter_keeps_exactly_the_wanted_rows(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(0)
    ids = _ids()
    for name, order in (("sorted", ids), ("shuffled", list(rng.permutation(ids)))):
        _write(tmp_path / f"{name}.parquet", order)
        keys = pl.DataFrame({"wb_id": ["10000005", "10000007", "10001500"]})
        got = scan_with_key_filter(str(tmp_path / f"{name}.parquet"), ["wb_id"], keys)
        assert sorted(got.collect()["wb_id"].to_list()) == keys["wb_id"].to_list()


def test_sorted_file_skips_row_groups(tmp_path: pathlib.Path) -> None:
    _write(tmp_path / "sorted.parquet", _ids())
    code = (
        "import polars as pl, sys\n"
        "from core_lens.utils.polars_utils import scan_with_key_filter\n"
        "k = pl.DataFrame({'wb_id': ['10000005', '10000007']})\n"
        "scan_with_key_filter(sys.argv[1], ['wb_id'], k).collect()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "sorted.parquet")],
        env={**os.environ, "POLARS_VERBOSE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"reading (\d+) / (\d+) row groups", proc.stderr)
    assert m is not None, proc.stderr[-500:]
    assert (int(m[1]), int(m[2])) == (1, N // GROUP)
