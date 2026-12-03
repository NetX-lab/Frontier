"""Measure NIXL KV-cache READs between prefill and decode ranks as vLLM v0.28 issues them.

Run under ``torchrun`` on two nodes with ``nproc_per_node`` equal to the TP
size: node rank 0 holds the prefill (P) ranks, node rank 1 the decode (D)
ranks. Each D rank pairs with the P rank of the same TP index, which is the
only source an MLA model reads from when P and D use the same TP size
(nixl/tp_mapping.py, nixl/pull_worker.py ``_read_blocks_for_req``).

Each rank registers one NIXL region per KV-cache owner layer with
``num_gpu_blocks`` blocks (nixl/base_worker.py ``register_kv_caches``) and
preps one descriptor list of ``num_regions x num_gpu_blocks`` block
descriptors in region-major order (``_build_fa_local``). A request READ is one
``make_prepped_xfer`` over the descriptor ids of its blocks in every region
(``_compute_desc_ids``) followed by ``transfer``, with a notification to the
P rank (``_read_blocks``).

A case sets the prompt length, how many TP pairs read at once (1, or all of
them as in a real MLA transfer) and how many requests each D rank has in
flight. ``grid`` is a list of grid blocks whose cross products are joined, so
long prompts can use fewer requests in flight than the D block pool rejects.
The cases run ``passes`` times, each pass in an order shuffled with
``shuffle_seed + pass``. Each repeat starts after a CPU barrier; a D rank times
the descriptor preparation, the post, and the wait until every READ reports
``DONE``. Rank 0 appends one JSON line per (pass, case) to
``<output_dir>/nixl_reads.jsonl`` and writes ``nixl_summary.csv``, whose
bandwidth columns are in gigabytes per second.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from frontier.profiling.collectives.vllm_collective_benchmark import pass_order, write_csv
from frontier.profiling.common.version_args import add_vllm_version_argument
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    detect_platform,
    ensure_unverified_runtime_output_allowed,
    validate_worker_payloads_or_quarantine,
    write_unverified_debug_quarantine,
    write_verified_provenance_sidecar,
)
from frontier.provenance import StagedGenerationPublisher
from frontier.provenance.contract import DeclaredInstrumentation, LaunchTopology

NIXL_MEMORY_TYPE = "VRAM"
LOCAL_AGENT = "NIXL_INIT_AGENT"


@dataclass(frozen=True)
class KVRegionLayout:
    """Per-region bytes of one KV block, in vLLM's region registration order."""

    region_block_bytes: tuple[int, ...]
    block_size: int
    num_gpu_blocks: int
    # Packed V4: native _compute_desc_ids concatenates live IDs from all groups.
    # Each selected physical block transfers the complete packed region.
    logical_groups: tuple[tuple[int, int | None], ...] = ()

    @classmethod
    def from_config(cls, config: dict) -> "KVRegionLayout":
        regions = tuple(int(group["block_bytes"]) for group in config["regions"]
                        for _ in range(int(group["count"])))
        groups = tuple((int(g["block_size"]), g.get("window_tokens"))
                       for g in config.get("logical_groups", []))
        layout = cls(regions, int(config["block_size"]), int(config["num_gpu_blocks"]), groups)
        if not regions or min(regions) <= 0 or min(layout.block_size, layout.num_gpu_blocks) <= 0:
            raise ValueError("KV regions, block size and pool must be positive")
        if any(b <= 0 or (w is not None and (type(w) is not int or w <= 0))
               for b, w in groups):
            raise ValueError("Invalid logical group block size or window")
        expected = int(config["resident_bytes_per_block"])
        if layout.block_bytes != expected:
            raise ValueError(f"Regions sum to {layout.block_bytes} bytes per block, "
                             f"the cache contract states {expected}")
        return layout

    def request_blocks(self, tokens: int) -> int:
        """Live handoff IDs, excluding pruned/null prefixes; full-cache default.

        Native SlidingWindowManager skips floor((T-window+1)/B) whole blocks.
        The packed connector concatenates the selected IDs of all groups.
        """
        if tokens <= 0:
            raise ValueError("Prompt tokens must be positive")
        groups = self.logical_groups or ((self.block_size, None),)
        return sum(-(-tokens // b) - (max(0, tokens - w + 1) // b if w else 0)
                   for b, w in groups)

    @property
    def num_regions(self) -> int:
        return len(self.region_block_bytes)

    @property
    def block_bytes(self) -> int:
        return sum(self.region_block_bytes)


@dataclass(frozen=True)
class ReadCase:
    name: str
    prompt_tokens: int
    blocks_per_request: int
    active_pairs: int
    requests_in_flight: int


def descriptor_ids(num_regions: int, num_blocks: int, block_ids: list[int]) -> list[int]:
    """Region-major descriptor ids of ``block_ids`` (base_worker ``_compute_desc_ids``)."""
    return [region * num_blocks + block for region in range(num_regions)
            for block in block_ids]


def block_descriptors(base_addresses: list[int], layout: KVRegionLayout,
                      device: int) -> list[tuple[int, int, int]]:
    """(address, length, device) of every block of every region (``_build_fa_local``)."""
    return [(base + block * length, length, device)
            for base, length in zip(base_addresses, layout.region_block_bytes)
            for block in range(layout.num_gpu_blocks)]


def request_block_ids(case: ReadCase) -> list[list[int]]:
    """Distinct block ranges for the requests a D rank keeps in flight."""
    n = case.blocks_per_request
    return [list(range(i * n, (i + 1) * n)) for i in range(case.requests_in_flight)]


def read_cases(grids: list[dict], layout: KVRegionLayout, pairs: int) -> list[ReadCase]:
    """Cases of every grid block; ``pairs`` is the number of P/D rank pairs."""
    cases = []
    for grid in grids:
        for tokens in grid["prompt_tokens"]:
            blocks = layout.request_blocks(int(tokens))
            for active in grid["active_pairs"]:
                if not 0 < active <= pairs:
                    raise ValueError(f"active_pairs={active} outside 1..{pairs}")
                for in_flight in grid["requests_in_flight"]:
                    if type(in_flight) is not int or in_flight < 1:
                        raise ValueError("Requests in flight must be positive integers")
                    if blocks * in_flight > layout.num_gpu_blocks:
                        raise ValueError(f"{in_flight} requests of {blocks} blocks exceed "
                                         f"{layout.num_gpu_blocks} GPU blocks")
                    cases.append(ReadCase(f"t{tokens}_pairs{active}_inflight{in_flight}",
                                          int(tokens), blocks, int(active), int(in_flight)))
    names = [case.name for case in cases]
    if len(set(names)) != len(names):
        raise ValueError("Grid blocks repeat a case")
    return cases


def summarize_case(record: dict) -> dict:
    """Critical-path statistics of one case from the active D ranks' repeats."""
    per_rank = [r["timings"] for r in record["readers"]]
    complete = [max(t["complete_us"] for t in repeat) for repeat in zip(*per_rank)]
    prep = [max(t["prep_us"] for t in repeat) for repeat in zip(*per_rank)]
    median = statistics.median(complete)
    total_bytes = record["bytes_per_reader"] * len(per_rank)
    return {
        "pass": record["pass"],
        "case": record["case"], "prompt_tokens": record["prompt_tokens"],
        "blocks_per_request": record["blocks_per_request"],
        "active_pairs": record["active_pairs"],
        "requests_in_flight": record["requests_in_flight"],
        "descriptors_per_request": record["descriptors_per_request"],
        "bytes_per_reader": record["bytes_per_reader"],
        "complete_median_us": median, "complete_min_us": min(complete),
        "complete_max_us": max(complete),
        "complete_p90_us": sorted(complete)[min(len(complete) - 1, int(0.9 * len(complete)))],
        "prep_median_us": statistics.median(prep),
        "per_reader_gigabytes_per_s": record["bytes_per_reader"] / median / 1e3,
        "aggregate_gigabytes_per_s": total_bytes / median / 1e3,
        "data_verified": all(r["data_verified"] for r in record["readers"]),
        "notifications_received": record["notifications_received"],
        "notifications_expected": record["notifications_expected"],
    }


class KVReadPeer:
    """One rank of ``pairs`` P/D rank pairs.

    Ranks below ``pairs`` are P; rank ``p + pairs`` reads from P rank ``p``.
    The caller initializes the torch default process group first.
    """

    def __init__(self, config: dict, layout: KVRegionLayout, pairs: int):
        import torch
        import torch.distributed as dist
        from nixl._api import nixl_agent, nixl_agent_config

        self.torch, self.dist = torch, dist
        self.layout = layout
        self.rank = int(os.environ["RANK"])
        self.local_rank = int(os.environ["LOCAL_RANK"])
        if dist.get_world_size() != 2 * pairs:
            raise ValueError(f"WORLD_SIZE must be twice the {pairs} P/D pairs")
        self.is_reader = self.rank >= pairs
        self.pair_index = self.rank % pairs
        torch.cuda.set_device(self.local_rank)
        # One tensor per region, as each owner layer has its own cache tensor.
        self.regions = [torch.empty((layout.num_gpu_blocks, length), dtype=torch.uint8,
                                    device="cuda") for length in layout.region_block_bytes]
        for index, region in enumerate(self.regions):
            region.fill_(0 if self.is_reader else self._pattern(index))
        torch.cuda.synchronize()
        role = "decode" if self.is_reader else "prefill"
        self.agent = nixl_agent(f"{role}-{self.pair_index}-{os.getpid()}", nixl_agent_config(
            num_threads=int(config["nixl_num_threads"]), capture_telemetry=True))
        self.registration = self.agent.get_reg_descs(
            [(r.data_ptr(), r.nbytes, self.local_rank, "") for r in self.regions],
            NIXL_MEMORY_TYPE)
        self.agent.register_memory(self.registration, backends=["UCX"])
        own = {"metadata": self.agent.get_agent_metadata(),
               "bases": [r.data_ptr() for r in self.regions], "device": self.local_rank}
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, own)
        if self.is_reader:
            source = everyone[self.pair_index]
            self.remote_agent = self.agent.add_remote_agent(source["metadata"])
            self.local_dlist = self._prep(LOCAL_AGENT, own["bases"], self.local_rank)
            self.remote_dlist = self._prep(self.remote_agent, source["bases"],
                                           source["device"])
        self.environment = {
            "ucx_net_devices": os.environ.get("UCX_NET_DEVICES"),
            "ucx_backend_params": self.agent.get_backend_params("UCX"),
        }

    @staticmethod
    def _pattern(region_index: int) -> int:
        return region_index % 251 + 1

    def _prep(self, agent_name, bases, device):
        descs = self.agent.get_xfer_descs(block_descriptors(bases, self.layout, device),
                                          NIXL_MEMORY_TYPE)
        return self.agent.prep_xfer_dlist(agent_name, descs)

    def post_reads(self, case: ReadCase, tag: str) -> dict:
        """Prepare and post the case's READs; return the in-flight reads."""
        ids = [descriptor_ids(self.layout.num_regions, self.layout.num_gpu_blocks, blocks)
               for blocks in request_block_ids(case)]
        start = time.perf_counter()
        requests = [self.agent.make_prepped_xfer(
            "READ", self.local_dlist, desc_ids, self.remote_dlist, desc_ids,
            notif_msg=f"{tag}:{i}".encode()) for i, desc_ids in enumerate(ids)]
        prepared = time.perf_counter()
        states = [self.agent.transfer(request) for request in requests]
        return {"case": case, "requests": requests, "start": start, "prepared": prepared,
                "posted": time.perf_counter(), "done": None,
                "pending": {i for i, state in enumerate(states) if state != "DONE"}}

    def reads_done(self, reads: dict) -> bool:
        """Poll the in-flight reads once; True once every READ reported ``DONE``.

        The first poll that sees them all done stamps ``reads["done"]``.
        """
        for i in list(reads["pending"]):
            state = self.agent.check_xfer_state(reads["requests"][i])
            if state == "ERR":
                raise RuntimeError(f"NIXL READ failed in {reads['case'].name}")
            if state == "DONE":
                reads["pending"].discard(i)
        if not reads["pending"] and reads["done"] is None:
            reads["done"] = time.perf_counter()
        return reads["done"] is not None

    def finish_reads(self, reads: dict) -> dict:
        """Wait for the reads, release them, and return their timings in microseconds."""
        while not self.reads_done(reads):
            pass
        for request in reads["requests"]:
            self.agent.release_xfer_handle(request)
        start = reads["start"]
        return {"prep_us": (reads["prepared"] - start) * 1e6,
                "post_us": (reads["posted"] - reads["prepared"]) * 1e6,
                "complete_us": (reads["done"] - start) * 1e6}

    def verify(self, case: ReadCase) -> bool:
        used = case.blocks_per_request * case.requests_in_flight
        return all(bool((region[:used] == self._pattern(i)).all())
                   for i, region in enumerate(self.regions))

    def clear(self) -> None:
        """Zero the reader's regions so ``verify`` sees only data the READs bring."""
        for region in self.regions:
            region.zero_()
        self.torch.cuda.synchronize()

    def drain_notifications(self, expected: int, seconds: float) -> int:
        """Count READ notifications on a P rank until ``expected`` arrive or time runs out."""
        received = 0
        deadline = time.monotonic() + seconds
        while received < expected and time.monotonic() < deadline:
            received += sum(len(m) for m in self.agent.get_new_notifs().values())
            time.sleep(0.001)
        return received

    def run_case(self, case: ReadCase, settings: dict, pass_index: int) -> dict | None:
        dist = self.dist
        active = self.is_reader and self.pair_index < case.active_pairs
        if active:
            self.clear()
        timings, verified, notifications = [], None, 0
        for repeat in range(settings["warmup"] + settings["repeats"]):
            dist.barrier()
            if active:
                timing = self.finish_reads(self.post_reads(
                    case, f"{pass_index}:{case.name}:{repeat}"))
                if repeat >= settings["warmup"]:
                    timings.append(timing)
                if verified is None:
                    verified = self.verify(case)
        dist.barrier()
        if not self.is_reader:
            expected = (case.requests_in_flight * (settings["warmup"] + settings["repeats"])
                        if self.pair_index < case.active_pairs else 0)
            notifications = self.drain_notifications(
                expected, settings["notification_wait_seconds"])
        local = {"rank": self.rank, "reader": active, "timings": timings,
                 "data_verified": verified, "notifications": notifications}
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local)
        if self.rank != 0:
            return None
        readers = [g for g in gathered if g["reader"]]
        per_reader = case.blocks_per_request * case.requests_in_flight * self.layout.block_bytes
        return {
            "pass": pass_index, "case": case.name, "prompt_tokens": case.prompt_tokens,
            "blocks_per_request": case.blocks_per_request,
            "active_pairs": case.active_pairs,
            "requests_in_flight": case.requests_in_flight,
            "descriptors_per_request": case.blocks_per_request * self.layout.num_regions,
            "bytes_per_reader": per_reader, "readers": readers,
            "notifications_received": sum(g["notifications"] for g in gathered),
            "notifications_expected": case.active_pairs * case.requests_in_flight
            * (settings["warmup"] + settings["repeats"]),
        }

    def attest_runtime(
        self,
        *,
        vllm_version: str,
        allow_unverified_runtime: bool = False,
    ) -> list[tuple[dict | None, str | None]]:
        """Attest all torchrun NIXL ranks and gather across the world."""
        platform = detect_platform(self.torch)
        try:
            receipt = attest_worker_runtime(
                vllm_version_label=vllm_version,
                op_family="nixl_kv_read",
                mode="native",
                executed_provider="vllm_nixl_kv_read",
                declared_instrumentation=DeclaredInstrumentation(kind="none"),
                worker_kind="torchrun_rank",
                global_rank=self.rank,
                local_rank=self.local_rank,
                platform=platform,
                torch_module=self.torch,
            )
            local_item: tuple[dict | None, str | None] = (receipt.to_dict(), None)
        except Exception as exc:
            if not allow_unverified_runtime:
                raise
            local_item = (None, f"rank {self.rank}: {exc}")
        gathered: list[tuple[dict | None, str | None]] = [None] * self.dist.get_world_size()  # type: ignore[list-item]
        self.dist.all_gather_object(gathered, local_item)
        return gathered

    def close(self):
        if self.is_reader:
            self.agent.release_dlist_handle(self.local_dlist)
            self.agent.release_dlist_handle(self.remote_dlist)
        self.agent.deregister_memory(self.registration)
        self.dist.barrier()


def init_process_group(config: dict) -> None:
    """Gloo default process group, which carries barriers and metadata exchange."""
    import torch.distributed as dist

    dist.init_process_group("gloo", timeout=datetime.timedelta(
        seconds=int(config["process_group_timeout_seconds"])))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_vllm_version_argument(parser)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--list-cases", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = json.loads(args.config.read_text())
    layout = KVRegionLayout.from_config(config["kv_cache"])
    pairs = int(config["tensor_parallel_size"])
    cases = read_cases(config["grid"], layout, pairs)
    settings = {key: int(config[key]) for key in
                ("warmup", "repeats", "notification_wait_seconds", "passes", "shuffle_seed")}
    if args.list_cases:
        for case in cases:
            print(case.name, case.blocks_per_request * layout.num_regions,
                  case.blocks_per_request * case.requests_in_flight * layout.block_bytes)
        print("cases", len(cases), "passes", settings["passes"],
              "measurements", len(cases) * settings["passes"])
        return
    output = Path(config["output_dir"])
    suppressed_paths = (
        output / "nixl_plan.json",
        output / "nixl_reads.jsonl",
        output / "nixl_summary.csv",
        output / "nixl_summary_provenance.json",
    )
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    ensure_unverified_runtime_output_allowed(
        [output, *suppressed_paths], allow_unverified_runtime=allow_unverified
    )
    pre_rank = int(os.environ.get("RANK", "0"))
    try:
        check_vllm_version(args.vllm_version)
    except Exception as exc:
        if allow_unverified:
            if pre_rank == 0:
                write_unverified_debug_quarantine(
                    target_path=output / "nixl_summary.csv",
                    default_stem="nixl_summary",
                    vllm_version_label=args.vllm_version,
                    producer_family="nixl_kv_read",
                    op_family="nixl_kv_read",
                    execution_mode="native",
                    executed_provider="vllm_nixl_kv_read",
                    errors=(str(exc),),
                    suppressed_production_paths=suppressed_paths,
                )
            return
        raise
    init_process_group(config)
    peer = KVReadPeer(config, layout, pairs)
    world_size = int(peer.dist.get_world_size())
    nnodes = max(1, len({peer.rank < pairs})) if world_size == 2 * pairs else 1
    if world_size % nnodes != 0:
        nnodes = 1
    topology = LaunchTopology(
        launcher="torchrun",
        world_size=world_size,
        nnodes=nnodes,
        nproc_per_node=max(1, world_size // nnodes),
        tp_size=pairs,
    )
    platform = detect_platform(peer.torch)
    gathered = peer.attest_runtime(
        vllm_version=args.vllm_version,
        allow_unverified_runtime=allow_unverified,
    )
    errors = [err for _, err in gathered if err is not None]
    if errors or any(r is None for r, _ in gathered):
        if allow_unverified:
            if peer.rank == 0:
                write_unverified_debug_quarantine(
                    target_path=output / "nixl_summary.csv",
                    default_stem="nixl_summary",
                    vllm_version_label=args.vllm_version,
                    producer_family="nixl_kv_read",
                    op_family="nixl_kv_read",
                    execution_mode="native",
                    executed_provider="vllm_nixl_kv_read",
                    errors=tuple(errors) or ("Missing worker attestation receipt",),
                    suppressed_production_paths=suppressed_paths,
                    launch_topology=topology,
                )
            peer.close()
            return
        raise RuntimeError(f"NIXL worker attestation failed: {errors}")

    payloads = [r for r, _ in gathered if r is not None]
    validated_receipts = ()
    if peer.rank == 0:
        validated_receipts, qpath = validate_worker_payloads_or_quarantine(
            payloads,
            allow_unverified_runtime=allow_unverified,
            target_path=output / "nixl_summary.csv",
            default_stem="nixl_summary",
            vllm_version_label=args.vllm_version,
            platform=platform,
            producer_family="nixl_kv_read",
            op_family="nixl_kv_read",
            execution_mode="native",
            launch_topology=topology,
            suppressed_production_paths=suppressed_paths,
            allow_shared_device_uuid=(world_size == 1),
        )
        quarantined = qpath is not None
    else:
        quarantined = False
    flag = [quarantined]
    peer.dist.broadcast_object_list(flag, src=0)
    if flag[0]:
        peer.close()
        return

    rows = []
    publisher = None
    staged_plan = None
    staged_reads = None
    if peer.rank == 0:
        publisher = StagedGenerationPublisher(output, "nixl_kv_read")
        staged_plan = publisher.stage_text(
            "nixl_plan.json",
            json.dumps(
                {"config": config, "cases": len(cases), "environment": peer.environment},
                indent=2,
                default=str,
            ),
            logical_name="nixl_plan.json",
            measurement_family="NIXL_READ",
            flat_path=output / "nixl_plan.json",
        )
        staged_reads = publisher.staged_path("nixl_reads.jsonl")
    for pass_index in range(settings["passes"]):
        for case in pass_order(cases, settings["shuffle_seed"], pass_index):
            record = peer.run_case(case, settings, pass_index)
            if record is not None:
                reads_target = staged_reads if staged_reads is not None else (output / "nixl_reads.jsonl")
                with reads_target.open("a") as log:
                    log.write(json.dumps(record) + "\n")
                rows.append(summarize_case(record))
    if peer.rank == 0 and publisher is not None:
        summary_csv = output / "nixl_summary.csv"
        staged_summary_csv = publisher.staged_path("nixl_summary.csv")
        write_csv(staged_summary_csv, rows)
        if staged_summary_csv.is_file():
            publisher.register_artifact(
                "nixl_summary.csv",
                "nixl_summary.csv",
                "NIXL_READ",
                flat_path=summary_csv,
            )
        if staged_reads is not None and staged_reads.is_file():
            publisher.register_artifact(
                "nixl_reads.jsonl",
                "nixl_reads.jsonl",
                "NIXL_READ",
                flat_path=output / "nixl_reads.jsonl",
            )
        primary = staged_summary_csv if staged_summary_csv.is_file() else staged_plan
        artifacts = tuple(
            p for p in (staged_summary_csv, staged_plan, staged_reads) if p is not None and p.is_file()
        )
        staged_sidecar = publisher.staged_path("nixl_summary_provenance.json")
        provenance_env, written_sidecar = write_verified_provenance_sidecar(
            primary_artifact_path=primary,
            artifact_paths=artifacts,
            vllm_version_label=args.vllm_version,
            platform=platform,
            op_family="nixl_kv_read",
            producer_family="nixl_kv_read",
            execution_mode="native",
            measurement_family="NIXL_READ",
            launch_topology=topology,
            participant_receipts=validated_receipts,
            device_sku=validated_receipts[0].device_name,
            allow_shared_device_uuid=(world_size == 1),
            sidecar_output_path=staged_sidecar,
            v1_sidecar={
                "cases": len(cases),
                "pairs": pairs,
                "environment": peer.environment,
            },
        )
        publisher.register_mirror(written_sidecar.name, output / "nixl_summary_provenance.json")
        case_keys = tuple(dict.fromkeys(str(r.get("case", idx)) for idx, r in enumerate(rows)))
        publisher.commit(
            provenance=provenance_env,
            expected_cases=case_keys or ("nixl_kv_read:plan",),
        )
    peer.close()


if __name__ == "__main__":
    main()
