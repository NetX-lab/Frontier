"""Immutable .flut binary archive format with zero-copy mmap loading.

Strictly imports only the Python standard library and NumPy so runtime loading
never pulls in pandas, scikit-learn, or Frontier entity modules.

Binary layout:
  [0..64)                    64-byte header (<8sIIQ32sQ)
  [64..manifest_offset)      64-byte-aligned raw binary tensor sections
  [manifest_offset..EOF)     UTF-8 JSON manifest describing sections & metadata
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

FLUT_MAGIC = b"FLUT0001"
FLUT_FORMAT_VERSION = 1
FLUT_HEADER_SIZE = 64
FLUT_ALIGN = 64

# 8s magic, I version, I flags, Q header_size, 32s provenance_sha256, Q manifest_offset
_HEADER_STRUCT = struct.Struct("<8sIIQ32sQ")
assert _HEADER_STRUCT.size == FLUT_HEADER_SIZE

# Header capability flags
FLAG_HAS_DSV4 = 1 << 0
FLAG_HAS_DENSE = 1 << 1
FLAG_HAS_MOE = 1 << 2
FLAG_HAS_CC_CURVES = 1 << 3
FLAG_HAS_KERNEL_GAP = 1 << 4
FLAG_HAS_ROOFLINE = 1 << 5

# Section primitive kinds
KIND_DENSE_1D = "dense_1d"
KIND_EXACT_KV = "exact_kv"
KIND_FLAT_FOREST = "flat_forest"
KIND_LINEAR_MODEL = "linear_model"
KIND_CC_CURVE = "cc_curve"


def _align_up(offset: int, align: int = FLUT_ALIGN) -> int:
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def compute_provenance_sha256(
    input_files: Mapping[str, str | os.PathLike[str]],
    identity: Mapping[str, Any],
) -> Tuple[bytes, Dict[str, str]]:
    """Compute a deterministic SHA-256 digest over input files and model identity."""
    per_file: Dict[str, str] = {}
    h = hashlib.sha256()
    identity_bytes = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    h.update(b"identity:")
    h.update(identity_bytes)
    h.update(b"\n")
    for label in sorted(input_files):
        path = Path(input_files[label])
        fh = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        digest = fh.hexdigest()
        per_file[label] = digest
        h.update(f"{label}:{path.name}:{digest}\n".encode("utf-8"))
    return h.digest(), per_file


def _normalize_sha256_bytes(value: bytes | str) -> bytes:
    if isinstance(value, str):
        raw = bytes.fromhex(value)
    elif isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
    else:
        raise TypeError(f"Expected 32-byte digest or hex string, got {type(value).__name__}")
    if len(raw) != 32:
        raise ValueError(f"SHA-256 digest must be 32 bytes, got {len(raw)}")
    return raw


class FlutBuilder:
    """Collects typed numpy arrays into 64-byte-aligned .flut sections."""

    def __init__(self) -> None:
        self._blobs: list[Tuple[str, bytes, int, list[int], str]] = []
        self._cursor = FLUT_HEADER_SIZE
        self._array_meta: Dict[str, Dict[str, Any]] = {}
        self._tables: Dict[str, Dict[str, Any]] = {}

    def add_array(self, name: str, arr: np.ndarray, *, dtype: Any = None) -> str:
        """Register a contiguous read-only array blob and return its section name."""
        if name in self._array_meta:
            raise ValueError(f"Duplicate .flut array section: {name}")
        target = np.ascontiguousarray(arr, dtype=dtype if dtype is not None else arr.dtype)
        offset = _align_up(self._cursor)
        pad = offset - self._cursor
        raw = target.tobytes(order="C")
        self._blobs.append((name, raw, pad, list(target.shape), np.dtype(target.dtype).str))
        self._array_meta[name] = {
            "offset": offset,
            "nbytes": len(raw),
            "shape": list(target.shape),
            "dtype": np.dtype(target.dtype).str,
        }
        self._cursor = offset + len(raw)
        return name

    def add_dense_1d(
        self,
        name: str,
        values: np.ndarray,
        *,
        x_min: int = 0,
        kernel_counts: Optional[np.ndarray] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        val_sec = self.add_array(f"{name}.values", values, dtype=np.float32)
        entry: Dict[str, Any] = {
            "kind": KIND_DENSE_1D,
            "values": val_sec,
            "x_min": int(x_min),
            "x_max": int(x_min + len(values) - 1),
        }
        if kernel_counts is not None:
            kc_sec = self.add_array(f"{name}.kernel_counts", kernel_counts, dtype=np.float32)
            entry["kernel_counts"] = kc_sec
        if meta:
            entry["meta"] = meta
        self._tables[name] = entry

    def add_exact_kv(
        self,
        name: str,
        keys: np.ndarray,
        values: np.ndarray,
        *,
        kernel_counts: Optional[np.ndarray] = None,
        feature_names: Optional[list[str]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        keys2d = np.ascontiguousarray(keys, dtype=np.float64)
        if keys2d.ndim == 1:
            keys2d = keys2d[:, None]
        vals1d = np.ascontiguousarray(values, dtype=np.float32)
        if len(keys2d) != len(vals1d):
            raise ValueError(f"{name}: keys len {len(keys2d)} != values len {len(vals1d)}")
        # Sort lexicographically across columns so C binary search is exact.
        if len(keys2d) > 1:
            order = np.lexsort(keys2d[:, ::-1].T)
            keys2d = np.ascontiguousarray(keys2d[order])
            vals1d = np.ascontiguousarray(vals1d[order])
            if kernel_counts is not None:
                kernel_counts = np.ascontiguousarray(kernel_counts[order], dtype=np.float32)
        entry: Dict[str, Any] = {
            "kind": KIND_EXACT_KV,
            "keys": self.add_array(f"{name}.keys", keys2d, dtype=np.float64),
            "values": self.add_array(f"{name}.values", vals1d, dtype=np.float32),
            "n_rows": int(keys2d.shape[0]),
            "n_features": int(keys2d.shape[1]),
        }
        if kernel_counts is not None:
            entry["kernel_counts"] = self.add_array(
                f"{name}.kernel_counts", kernel_counts, dtype=np.float32
            )
        if feature_names is not None:
            entry["feature_names"] = list(feature_names)
        if meta:
            entry["meta"] = meta
        self._tables[name] = entry

    def add_flat_forest(
        self,
        name: str,
        *,
        tree_offsets: np.ndarray,
        children_left: np.ndarray,
        children_right: np.ndarray,
        feature: np.ndarray,
        threshold: np.ndarray,
        value: np.ndarray,
        n_features: int,
        feature_min: np.ndarray,
        feature_max: np.ndarray,
        feature_names: Optional[list[str]] = None,
        exact_kv_keys: Optional[np.ndarray] = None,
        exact_kv_values: Optional[np.ndarray] = None,
        ratio_scale_col: int = -1,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        entry: Dict[str, Any] = {
            "kind": KIND_FLAT_FOREST,
            "n_trees": int(len(tree_offsets) - 1),
            "n_features": int(n_features),
            "ratio_scale_col": int(ratio_scale_col),
            "tree_offsets": self.add_array(f"{name}.tree_offsets", tree_offsets, dtype=np.int32),
            "children_left": self.add_array(f"{name}.children_left", children_left, dtype=np.int32),
            "children_right": self.add_array(f"{name}.children_right", children_right, dtype=np.int32),
            "feature": self.add_array(f"{name}.feature", feature, dtype=np.int32),
            "threshold": self.add_array(f"{name}.threshold", threshold, dtype=np.float32),
            "value": self.add_array(f"{name}.value", value, dtype=np.float32),
            "feature_min": self.add_array(f"{name}.feature_min", feature_min, dtype=np.float64),
            "feature_max": self.add_array(f"{name}.feature_max", feature_max, dtype=np.float64),
        }
        if feature_names is not None:
            entry["feature_names"] = list(feature_names)
        if exact_kv_keys is not None and exact_kv_values is not None and len(exact_kv_values) > 0:
            ek = np.ascontiguousarray(exact_kv_keys, dtype=np.float64)
            if ek.ndim == 1:
                ek = ek[:, None]
            ev = np.ascontiguousarray(exact_kv_values, dtype=np.float32)
            if len(ek) > 1:
                order = np.lexsort(ek[:, ::-1].T)
                ek = np.ascontiguousarray(ek[order])
                ev = np.ascontiguousarray(ev[order])
            entry["exact_keys"] = self.add_array(f"{name}.exact_keys", ek, dtype=np.float64)
            entry["exact_values"] = self.add_array(f"{name}.exact_values", ev, dtype=np.float32)
        if meta:
            entry["meta"] = meta
        self._tables[name] = entry

    def add_cc_curve(
        self,
        name: str,
        sizes: np.ndarray,
        times_us: np.ndarray,
        *,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        s = np.ascontiguousarray(sizes, dtype=np.int64)
        t = np.ascontiguousarray(times_us, dtype=np.float64)
        if len(s) > 1:
            order = np.argsort(s, kind="mergesort")
            s = np.ascontiguousarray(s[order])
            t = np.ascontiguousarray(t[order])
        entry: Dict[str, Any] = {
            "kind": KIND_CC_CURVE,
            "sizes": self.add_array(f"{name}.sizes", s, dtype=np.int64),
            "times_us": self.add_array(f"{name}.times_us", t, dtype=np.float64),
            "size_min": int(s[0]) if len(s) else 0,
            "size_max": int(s[-1]) if len(s) else 0,
        }
        if meta:
            entry["meta"] = meta
        self._tables[name] = entry

    def write(
        self,
        path: str | os.PathLike[str],
        *,
        flags: int,
        provenance_sha256: bytes | str,
        manifest_extra: Mapping[str, Any],
    ) -> Path:
        """Atomically write the .flut archive beside ``path`` and fsync before replace."""
        digest = _normalize_sha256_bytes(provenance_sha256)
        manifest_offset = _align_up(self._cursor)
        manifest_pad = manifest_offset - self._cursor
        manifest: Dict[str, Any] = {
            **manifest_extra,
            "format_version": FLUT_FORMAT_VERSION,
            "provenance_sha256": digest.hex(),
            "arrays": self._array_meta,
            "tables": self._tables,
        }
        manifest_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
        header = _HEADER_STRUCT.pack(
            FLUT_MAGIC,
            FLUT_FORMAT_VERSION,
            int(flags),
            FLUT_HEADER_SIZE,
            digest,
            manifest_offset,
        )

        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Optional[str] = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".flut.tmp", dir=str(dest.parent))
            with os.fdopen(fd, "wb") as f:
                f.write(header)
                for _, raw, pad, _, _ in self._blobs:
                    if pad:
                        f.write(b"\x00" * pad)
                    f.write(raw)
                if manifest_pad:
                    f.write(b"\x00" * manifest_pad)
                f.write(manifest_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, dest)
            tmp_path = None
        except BaseException:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except FileNotFoundError:
                    pass
            raise
        return dest


@dataclass
class FlutArchive:
    """Zero-copy read-only mmap view over a compiled .flut archive."""

    path: Path
    flags: int
    provenance_sha256: bytes
    manifest: Dict[str, Any]
    _fd: int
    _mmap: mmap.mmap
    _array_cache: Dict[str, np.ndarray]

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_provenance_sha256: Optional[bytes | str] = None,
    ) -> "FlutArchive":
        file_path = Path(path)
        fd = os.open(file_path, os.O_RDONLY)
        mm: Optional[mmap.mmap] = None
        try:
            st = os.fstat(fd)
            if st.st_size < FLUT_HEADER_SIZE:
                raise ValueError(f"Invalid .flut file (truncated header): {file_path}")
            mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ, flags=mmap.MAP_SHARED)
            magic, version, flags, header_size, digest, manifest_offset = _HEADER_STRUCT.unpack_from(mm, 0)
            if magic != FLUT_MAGIC:
                raise ValueError(f"Invalid .flut magic {magic!r} in {file_path}")
            if version != FLUT_FORMAT_VERSION:
                raise ValueError(f"Unsupported .flut version {version} in {file_path}")
            if header_size != FLUT_HEADER_SIZE:
                raise ValueError(f"Unexpected .flut header size {header_size} in {file_path}")
            if manifest_offset > st.st_size or manifest_offset < FLUT_HEADER_SIZE:
                raise ValueError(f"Corrupt manifest_offset {manifest_offset} in {file_path}")
            if expected_provenance_sha256 is not None:
                expected = _normalize_sha256_bytes(expected_provenance_sha256)
                if digest != expected:
                    raise ValueError(
                        f"Provenance SHA-256 mismatch for {file_path}: "
                        f"got {digest.hex()}, expected {expected.hex()}"
                    )
            manifest_raw = mm[manifest_offset:]
            manifest = json.loads(manifest_raw.decode("utf-8"))
            return cls(
                path=file_path,
                flags=flags,
                provenance_sha256=digest,
                manifest=manifest,
                _fd=fd,
                _mmap=mm,
                _array_cache={},
            )
        except BaseException:
            if mm is not None:
                mm.close()
            os.close(fd)
            raise

    @property
    def provenance_hex(self) -> str:
        return self.provenance_sha256.hex()

    @property
    def tables(self) -> Dict[str, Dict[str, Any]]:
        return self.manifest["tables"]

    def array(self, section_name: str) -> np.ndarray:
        """Return a zero-copy read-only NumPy view directly into the mmap."""
        cached = self._array_cache.get(section_name)
        if cached is not None:
            return cached
        info = self.manifest["arrays"][section_name]
        dtype = np.dtype(info["dtype"])
        offset = int(info["offset"])
        nbytes = int(info["nbytes"])
        shape = tuple(int(s) for s in info["shape"])
        if nbytes == 0:
            arr = np.empty(shape, dtype=dtype)
        else:
            arr = np.frombuffer(self._mmap, dtype=dtype, count=nbytes // dtype.itemsize, offset=offset)
            arr = arr.reshape(shape)
        self._array_cache[section_name] = arr
        return arr

    def close(self) -> None:
        self._array_cache.clear()
        if self._mmap is not None and not self._mmap.closed:
            try:
                self._mmap.close()
            except BufferError:
                pass
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "FlutArchive":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
