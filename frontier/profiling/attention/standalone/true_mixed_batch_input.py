"""Input specification for true mixed prefill+decode attention profiling."""

import json
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from typing import List

from frontier.operator_work.attention import attention_work


@dataclass
class TrueMixedBatchInput:
    """Per-request geometry, in the order consumed by the attention backend.

    - Prefill sequences consume ``prefill_seq_len`` new tokens.
    - Decode sequences consume exactly one new token each with existing KV cache.
    """

    prefill_seq_lens: List[int]
    prefill_kv_cache_sizes: List[int]
    decode_kv_cache_sizes: List[int]

    sweep_row_id: str | None = None

    def __post_init__(self) -> None:
        if self.sweep_row_id is None and not (self.prefill_seq_lens and self.decode_kv_cache_sizes):
            raise ValueError("True mixed input requires both prefill and decode requests")
        if not (self.prefill_seq_lens or self.decode_kv_cache_sizes):
            raise ValueError("An attention call must contain at least one request")
        if len(self.prefill_seq_lens) != len(self.prefill_kv_cache_sizes):
            raise ValueError("prefill_seq_lens and prefill_kv_cache_sizes must have the same length")
        if any(x <= 0 for x in self.prefill_seq_lens):
            raise ValueError("All prefill_seq_lens must be positive")
        if any(x < 0 for x in self.prefill_kv_cache_sizes):
            raise ValueError("All prefill_kv_cache_sizes must be non-negative")
        if any(x < 0 for x in self.decode_kv_cache_sizes):
            raise ValueError("All decode_kv_cache_sizes must be non-negative")

    @property
    def num_prefill_seqs(self) -> int:
        return len(self.prefill_seq_lens)

    @property
    def num_decode_seqs(self) -> int:
        return len(self.decode_kv_cache_sizes)

    @property
    def decode_batch_size(self) -> int:
        return self.num_decode_seqs

    @property
    def total_batch_size(self) -> int:
        return self.num_prefill_seqs + self.num_decode_seqs

    @property
    def total_prefill_tokens(self) -> int:
        return int(sum(self.prefill_seq_lens))

    @property
    def total_decode_tokens(self) -> int:
        return int(self.num_decode_seqs)

    @property
    def total_tokens(self) -> int:
        return self.total_prefill_tokens + self.total_decode_tokens

    @property
    def decode_avg_kv_cache_size(self) -> int:
        if self.num_decode_seqs == 0:
            return 0
        return int(sum(self.decode_kv_cache_sizes) / self.num_decode_seqs)

    @property
    def batch_composition_ratio(self) -> float:
        if self.total_batch_size == 0:
            return 0.0
        return float(self.num_prefill_seqs) / float(self.total_batch_size)

    @property
    def sequence_total_lens(self) -> List[int]:
        """KV cache tokens of each sequence after this step, prefills first."""
        return [
            seq_len + kv_cache
            for seq_len, kv_cache in zip(
                self.prefill_seq_lens,
                self.prefill_kv_cache_sizes,
            )
        ] + [kv_cache + 1 for kv_cache in self.decode_kv_cache_sizes]

    def is_valid(self, max_seq_len: int, max_batch_size: int) -> bool:
        if self.total_batch_size > max_batch_size:
            return False
        return all(x <= max_seq_len for x in self.sequence_total_lens)

    def is_under_memory_limit(self, max_num_blocks: int, block_size: int) -> bool:
        # The profiling wrapper gives every sequence its own blocks.
        return self.required_blocks(block_size) <= max_num_blocks

    def required_blocks(self, block_size: int) -> int:
        return sum(ceil(total_len / block_size) for total_len in self.sequence_total_lens)

    def to_dict(self) -> dict:
        mixed = bool(self.num_prefill_seqs and self.num_decode_seqs)
        row = {
            "prefill_seq_lens": self.prefill_seq_lens,
            "prefill_kv_cache_sizes": self.prefill_kv_cache_sizes,
            "decode_kv_cache_sizes": self.decode_kv_cache_sizes,
            "num_prefill_seqs": self.num_prefill_seqs,
            "num_decode_seqs": self.num_decode_seqs,
            "decode_batch_size": self.decode_batch_size,
            "total_batch_size": self.total_batch_size,
            "total_prefill_tokens": self.total_prefill_tokens,
            "total_decode_tokens": self.total_decode_tokens,
            "total_tokens": self.total_tokens,
            "decode_avg_kv_cache_size": self.decode_avg_kv_cache_size,
            "batch_composition_ratio": self.batch_composition_ratio,
            "mode": "true_mixed",
            "is_true_mixed_batch": mixed,
            # Keep compatibility fields for downstream readers.
            "is_mixed_batch": not mixed and self.num_prefill_seqs > 1,
            "is_prefill": bool(self.num_prefill_seqs),
            "batch_size": self.total_batch_size,
            "prefill_chunk_size": (
                self.total_prefill_tokens if self.num_prefill_seqs == 1 and not mixed else 0
            ),
            "kv_cache_size": (
                0 if mixed else (self.prefill_kv_cache_sizes or [self.decode_avg_kv_cache_size])[0]
            ),
        }

        if self.sweep_row_id is not None:
            row.update(
                sweep_row_id=self.sweep_row_id,
                mode="listed",
                seq_lens=self.prefill_seq_lens,
                **asdict(
                    attention_work(
                        prefill_query_tokens=self.prefill_seq_lens,
                        prefill_cached_tokens=self.prefill_kv_cache_sizes,
                        decode_context_tokens=self.decode_kv_cache_sizes,
                    )
                ),
            )
        return row

    def __repr__(self) -> str:
        return (
            "TrueMixedBatchInput("
            f"num_prefill_seqs={self.num_prefill_seqs}, "
            f"num_decode_seqs={self.num_decode_seqs}, "
            f"total_tokens={self.total_tokens}, "
            f"decode_avg_kv_cache_size={self.decode_avg_kv_cache_size}"
            ")"
        )


def read_attention_sweep(path: Path, max_model_len: int, max_batch_size: int) -> list[TrueMixedBatchInput]:
    batches = [TrueMixedBatchInput(**row) for row in json.loads(path.read_text())["rows"]]
    identities = set()
    for batch in batches:
        if not batch.sweep_row_id or batch.sweep_row_id in identities:
            raise ValueError(f"Missing or duplicate sweep row: {batch.sweep_row_id!r}")
        if not batch.is_valid(max_model_len, max_batch_size):
            raise ValueError(f"Batch {batch.sweep_row_id} exceeds the configured limits")
        identities.add(batch.sweep_row_id)
    if not batches:
        raise ValueError("Empty attention sweep")
    return batches
