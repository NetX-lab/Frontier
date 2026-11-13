"""The P0 table binds retained EP16 rows without admitting an unmeasured SP vector."""

import csv
import hashlib
import json
import math
from pathlib import Path

import pytest

from frontier.cc_backend import MeasuredCCBackend, MeasuredCCBackendConfig, MeasuredCCOutOfRangeError
from frontier.operators.spec import CollectiveImplementation
from frontier.types import ClusterType

ROOT = Path(__file__).resolve().parents[2]
GENERATION = ROOT / "data/profiling/network/h800_dgx/glm_p0_ep16_20261021a"
BASE = ROOT / "data/profiling/vllm/v0.28.0/network/h800_dgx/summary.csv"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def without_price(data: bytes) -> bytes:
    """The table as the receipts describe it, before last_entry_median_us was appended."""
    return b"".join(line.rsplit(b",", 1)[0] + b"\r\n" for line in data.splitlines())


def test_case_generation_preserves_original_rows_and_receipt():
    receipt = json.loads((GENERATION / "merge_receipt.json").read_text())
    provenance = json.loads((GENERATION / "provenance.json").read_text())
    statistic = json.loads((GENERATION / "summary_provenance.json").read_text())
    table = (GENERATION / "summary.csv").read_bytes()
    rows = list(csv.DictReader(table.decode().splitlines()))
    assert sha256(without_price(BASE.read_bytes())) == provenance["original_summary_sha256"]
    assert statistic["base"]["sha256"] == provenance["original_summary_sha256"]
    assert rows[:971] == list(csv.DictReader(BASE.open()))
    assert len(rows) == 1187
    assert {(r["group"], r["group_size"]) for r in rows[971:]} == {("ep", "16")}
    assert sha256(table) == statistic["sha256"]
    assert sha256(without_price(table)) == statistic["previous"]["sha256"] == provenance["output_sha256"]
    assert receipt["tables"]["summary.csv"]["sha256"] == provenance["output_sha256"]
    assert [r["output_rows"] for r in receipt["tables"]["summary.csv"]["sources"]] == [[0, 971], [971, 1187]]
    assert (GENERATION / "COMPLETE").read_text() == "status=0\n"


@pytest.mark.parametrize("role", [ClusterType.PREFILL, ClusterType.DECODE])
def test_ep16_dispatch_binds_but_exact_6144_idle_combine_remains_typed(role):
    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(GENERATION / "summary.csv")),
        role, "h800", "h800_dgx", 16,
    )
    dispatch = backend.predict_allgather(9_486_336, 16, comm_domain="EP")
    assert math.isfinite(dispatch) and dispatch > 0
    with pytest.raises(MeasuredCCOutOfRangeError, match="unequal SP rows \\(768, 1\\)") as caught:
        backend.predict_operator_collective(
            "reduce_scatter", CollectiveImplementation.GROUP_COORDINATOR_DIM0,
            75_595_776, 16, "EP", (768, 1),
        )
    assert caught.value.curve_key == ("reduce_scatterv", "ep", 16, None)
    assert caught.value.requested_bytes == 75_595_776
    assert caught.value.covered_range == (196608, 201326592)
