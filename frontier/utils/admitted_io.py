"""Runtime CSV reading gateway backed by consumer provenance admission."""

from __future__ import annotations

import io
import os
from typing import Any, Sequence

import pandas as pd

from frontier.provenance.admission import (
    AdmissionPolicy,
    AdmittedInput,
    RunAdmissionSnapshot,
    read_admitted_bytes,
)


def read_admitted_csv_with_metadata(
    path: str | os.PathLike[str],
    *,
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    **pd_kwargs: Any,
) -> tuple[pd.DataFrame, AdmittedInput]:
    """Read a profiling CSV through consumer admission and return ``(df, AdmittedInput)``."""
    raw_bytes, admitted = read_admitted_bytes(
        path,
        policy=policy,
        snapshot=snapshot,
        producer_family=producer_family,
        expected_vllm_version=expected_vllm_version,
    )
    frame = pd.read_csv(io.BytesIO(raw_bytes), **pd_kwargs)
    return frame, admitted


def read_admitted_csv(
    path: str | os.PathLike[str],
    *,
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    **pd_kwargs: Any,
) -> pd.DataFrame:
    """Read a profiling CSV strictly through consumer provenance admission."""
    frame, _ = read_admitted_csv_with_metadata(
        path,
        policy=policy,
        snapshot=snapshot,
        producer_family=producer_family,
        expected_vllm_version=expected_vllm_version,
        **pd_kwargs,
    )
    return frame


__all__ = [
    "read_admitted_csv",
    "read_admitted_csv_with_metadata",
]
