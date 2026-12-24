"""Common Random Numbers (CRN) stream manager for Frontier-Flash.

Pins deterministic, request-ID-keyed PRNG streams (Philox or PCG64) across
competing RSI candidates so scheduling reorderings or peer requests never
perturb per-request stopping hazards, speculative acceptance, or MoE routing.
"""

from __future__ import annotations

import hashlib
from typing import Dict, Literal, Tuple, Union

import numpy as np

KeyPart = Union[str, int]
BitGeneratorName = Literal["philox", "pcg64"]


def _splitmix64(x: int) -> int:
    """Fast deterministic 64-bit integer mixer."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


class CRNStreamManager:
    """Deterministic domain- and key-partitioned PRNG stream manager."""

    def __init__(
        self,
        master_seed: int = 42,
        bit_generator: BitGeneratorName = "philox",
    ) -> None:
        if bit_generator not in ("philox", "pcg64"):
            raise ValueError(
                f"Unsupported bit_generator={bit_generator!r}; expected 'philox' or 'pcg64'"
            )
        self.master_seed = int(master_seed)
        self.bit_generator: BitGeneratorName = bit_generator
        self._seed_bytes = str(self.master_seed).encode("ascii")
        self._streams: Dict[Tuple[str, Tuple[str, ...]], np.random.Generator] = {}
        self._req_base_hashes: Dict[Tuple[str, Tuple[str, ...]], int] = {}

    def derive_seed(self, domain: str, *keys: KeyPart) -> int:
        """Derive a collision-resistant 128-bit integer seed via BLAKE2b."""
        h = hashlib.blake2b(digest_size=16)
        h.update(self._seed_bytes)
        h.update(b"\x00")
        h.update(domain.encode("utf-8"))
        for k in keys:
            h.update(b"\x00")
            h.update(str(k).encode("utf-8"))
        return int.from_bytes(h.digest(), "little", signed=False)

    def _make_generator(self, seed: int) -> np.random.Generator:
        if self.bit_generator == "philox":
            return np.random.Generator(np.random.Philox(seed))
        return np.random.Generator(np.random.PCG64(seed))

    def stream(self, domain: str, *keys: KeyPart) -> np.random.Generator:
        """Return a cached Generator bound to (domain, *keys)."""
        norm_keys = tuple(str(k) for k in keys)
        cache_key = (domain, norm_keys)
        gen = self._streams.get(cache_key)
        if gen is None:
            gen = self._make_generator(self.derive_seed(domain, *norm_keys))
            self._streams[cache_key] = gen
        return gen

    def step_stream(
        self, domain: str, step_idx: int, layer_idx: int = 0
    ) -> np.random.Generator:
        """Stateless deterministic Generator for (domain, step_idx, layer_idx)."""
        return self._make_generator(self.derive_seed(domain, int(step_idx), int(layer_idx)))

    def fast_u64(self, domain: str, *keys: KeyPart) -> int:
        """Lightweight deterministic 64-bit integer draw without Generator allocation."""
        n = len(keys)
        if n == 0:
            base = self._req_base_hashes.get((domain, ()))
            if base is None:
                base = self.derive_seed(domain) & 0xFFFFFFFFFFFFFFFF
                self._req_base_hashes[(domain, ())] = base
            return _splitmix64(base)
        if n >= 2 and isinstance(keys[-1], int):
            prefix = tuple(str(k) for k in keys[:-1])
            ckey = (domain, prefix)
            base = self._req_base_hashes.get(ckey)
            if base is None:
                h = hashlib.blake2b(digest_size=8)
                h.update(self._seed_bytes)
                h.update(b"\x00")
                h.update(domain.encode("utf-8"))
                for p in prefix:
                    h.update(b"\x00")
                    h.update(p.encode("utf-8"))
                base = int.from_bytes(h.digest(), "little", signed=False)
                self._req_base_hashes[ckey] = base
            return _splitmix64(base ^ _splitmix64(keys[-1]))
        h = hashlib.blake2b(digest_size=8)
        h.update(self._seed_bytes)
        h.update(b"\x00")
        h.update(domain.encode("utf-8"))
        for k in keys:
            h.update(b"\x00")
            h.update(str(k).encode("utf-8"))
        return int.from_bytes(h.digest(), "little", signed=False)

    def fast_uniform(self, domain: str, *keys: KeyPart) -> float:
        """Deterministic float in [0.0, 1.0) without Generator allocation."""
        return (self.fast_u64(domain, *keys) >> 11) * (1.0 / (1 << 53))

    def release(self, domain: str, *keys: KeyPart) -> None:
        """Evict cached per-request stream state after a request completes."""
        norm_keys = tuple(str(k) for k in keys)
        self._streams.pop((domain, norm_keys), None)
        self._req_base_hashes.pop((domain, norm_keys), None)

    def reset(self) -> None:
        """Clear all cached streams for deterministic replay."""
        self._streams.clear()
        self._req_base_hashes.clear()
