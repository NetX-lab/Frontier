"""A10: replay P2-32/P2-64 on V4 operator costs, with a reproducible receipt.

Usage: a10_driver.py <case> <output root>   # p2_32 or p2_64

The input of a case is the native reference's retained flat config (case/inputs/frontier.json,
digest pinned in CASES). The driver rebuilds SimulationConfig from it through the existing flat
dataclass, applies only BINDING, the reference's block count, new output paths and the
operator-path fields, compares the decode KV admission with vLLM's logged maximum concurrency,
and runs the simulator. receipt.json records the source commit, the override diff, the fields
the current code adds with their defaults, and the KV admission check.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import MISSING, asdict, replace
from pathlib import Path

from a10_common import REPO, TASK, cache_inventory, table_record, sha256
from tests.integration.dsv4_operator_costs.recorded_paths import resolve_recorded_path

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPT_ROOT.parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests/fixtures/vllm_versions/v0.28.0/dsv4_operator_costs"
H200 = TASK / "h200_mainline"
# num_blocks and max_concurrency are the reference's vLLM values: serving/rank*.json inventory.cache.num_blocks and
# "Maximum concurrency for 7,168 tokens per request: X" in server.log, equal on every node of both roles.
CASES = {
    "p2_32": dict(
        input=H200 / "p2_32_reference/package_01/case/inputs/frontier.json",
        input_sha256="5ff79a515c470f3ea537c9b96777a805352660ec262ab00f018e49504cd88b43",
        num_blocks=109934, max_concurrency=37.34),
    "p2_64": dict(
        input=H200 / "p2_64_reference/package_01/case/inputs/frontier.json",
        input_sha256="3aac0a3f6b829a478b4a350614722d386398271d5eb0cf670299bc9a533c8cf4",
        num_blocks=112914, max_concurrency=38.35),
}
# The reference's KV binding and role settings.
BINDING = {
    "vllm_v1_scheduler_config_num_blocks_mode": "explicit",
    "replica_config_attention_backend": "FLASHMLA_SPARSE_DSV4",
    "replica_config_kv_cache_dtype": "fp8",
    "replica_config_indexer_kv_cache_dtype": "fp8",
    # The per-step ledger takes 64 MB for 3 requests of 4 tokens.
    "metrics_config_store_frontier_stage_batch_ledger": False,
}
GIT_TIMEOUT_S = 30
# P2-64 measured serving path, in ms; no engine-loop wait is included.
# a10/remainder/reference_split_stdout.txt:3: client dispatch -> proxy arrival.
# a10/k19/ingress_split_wave-20261030-01.txt:2: proxy_arrival->api_arrival;
# :3: api_arrival->add_enqueue (the 1.63 ms :4 engine-loop wait is excluded).
REQUEST_INGRESS_DELAY_MS = 10.3  # 0.6 + 3.11 + 6.59 ms
# a10/remainder/remainder_stdout.txt:8: p_update->prefill_response;
# a10/remainder/pairs_stdout.txt:19: prefill_response->d_add_enqueue.
# Both n=128 wave means; :20's 10.4 ms decode-loop wait is already modeled
# by nixl_read_completion=engine_step (A10 report section 3.6 observation 5).
REQUEST_HANDOFF_DELAY_MS = 11.4  # 2.3 + 9.1 ms
# P2-32 shares these values: no P2-32 add_enqueue recording exists, and its
# engine build, proxy and API server are the same (A10 report section 5.4).


def outputs(root, name):
    return {
        "metrics_config_output_dir": str(root / "metrics"),
        "metrics_config_cache_dir": str(root / "cache"),
        "metrics_config_run_id": f"a10_{name}_operator_path",
        "measured_cc_backend_config_cache_dir": str(root / "cc_cache"),
    }


def operator_fields():
    return dict(
        request_ingress_delay_ms=REQUEST_INGRESS_DELAY_MS,
        analytical_kv_cache_transfer_config_request_handoff_delay_ms=REQUEST_HANDOFF_DELAY_MS,
        decode_cuda_graph_mode="full_and_piecewise",
        replica_config_network_device="h200_dgx",
        analytical_kv_cache_transfer_config_nixl_read_completion="engine_step",
        cluster_config_decode_replica_scheduler_config_max_concurrent_batches=2,
        cudagraph_capture_sizes=json.loads(
            (REPO / "tests/fixtures/dsv4_native_dp_sync_rows.json").read_text()
        )["capture_sizes"],
    )


def migrate_flat_values(values, fields):
    """Apply the GLM schema map's added, replaced and removed keys to retained flat inputs."""
    from tests.e2e.refactor_fidelity.config_schema_maps import GLM_00D7E15A, SCHEDULER_CONFIG, condition_holds

    schema = replace(GLM_00D7E15A, changed_defaults=(), templates=(), files=(), category_moves=())
    merged = {**values, **fields}
    reference = {"sys_arch": values["sys_arch"]}

    def parent_of(config, path):
        parent = config
        for key in path.strip("/").split("/")[:-1]:
            parent = parent.setdefault(key, {})
        return parent, path.rsplit("/", 1)[-1]

    def selects(entry):
        """Tell whether the component type the input selects owns the entry's flat field."""
        if entry.condition:
            return condition_holds(reference, entry.condition)
        component = entry.path.strip("/").split("/")[-2]
        selected_type = merged.get(component + "_type")
        return selected_type is None or entry.flat_field.startswith(selected_type + "_" + component + "_")

    parent_of(reference, SCHEDULER_CONFIG + "/name")[0]["name"] = merged["replica_scheduler_config_type"]
    for entry in schema.added:
        parent_of(reference, entry.path)
    for entry in (*schema.replaced, *schema.removed):
        parent, leaf = parent_of(reference, entry.path)
        if entry.flat_field in merged and selects(entry):
            parent[leaf] = merged[entry.flat_field]
    for entry in schema.removed:
        if entry.active_when is not None and entry.flat_field in merged and selects(entry):
            parent, leaf = parent_of(reference, entry.path)
            key, _ = entry.active_when
            parent[key] = merged[entry.flat_field.removesuffix(leaf) + key]
    migrated = schema.migrate(reference)
    values, fields = dict(values), dict(fields)
    for entry in schema.added:
        if condition_holds(migrated, entry.condition):
            values[entry.flat_field] = entry.value
    for entry in schema.replaced:
        # The replacing field stays on the side that set the replaced one.
        side = fields if entry.flat_field in fields else values
        values.pop(entry.flat_field, None)
        fields.pop(entry.flat_field, None)
        parent, leaf = parent_of(migrated, entry.new_path)
        if selects(entry) and leaf in parent:
            side[entry.new_flat_field] = parent[leaf]
    for entry in schema.removed:
        values.pop(entry.flat_field, None)
        fields.pop(entry.flat_field, None)
    for entry in (*GLM_00D7E15A.templates, *GLM_00D7E15A.files, *GLM_00D7E15A.category_moves):
        for key, value in values.items():
            if (key == entry.field or key.endswith("_" + entry.field)) and value == entry.old:
                values[key] = entry.new
    return values, fields


def build_retained_input_config(name, case, root, fields):
    from frontier.config import SimulationConfig
    from frontier.config.flat_dataclass import create_flat_dataclass

    raw = case["input"].read_bytes()
    if hashlib.sha256(raw).hexdigest() != case["input_sha256"]:
        raise SystemExit(f"{case['input']} digest differs from the {name} retained input")
    values, fields = migrate_flat_values(json.loads(raw), fields)
    values = {
        key: str(resolve_recorded_path(value, repo=REPO, fixtures=FIXTURE_ROOT))
        if isinstance(value, str) and ("glm53-dsv4-vllm028/" in value or "task_memory/" in value)
        else value
        for key, value in values.items()
    }
    flat_cls = create_flat_dataclass(SimulationConfig)
    current = {field.name: field for field in flat_cls.__dataclass_fields__.values()}
    removed = sorted(set(values) - set(current))
    if removed:
        raise SystemExit(f"{name} fields no longer in SimulationConfig: {removed}")
    added = {}
    for field_name in sorted(set(current) - set(values)):
        field = current[field_name]
        if field.default is not MISSING:
            added[field_name] = field.default
        elif field.default_factory is not MISSING:
            added[field_name] = field.default_factory()
        else:
            raise SystemExit(f"required field {field_name} is not in the {name} input")
    overrides = {**BINDING, "vllm_v1_scheduler_config_num_blocks": case["num_blocks"],
                 **outputs(root, name), **fields}
    unknown = sorted(set(fields) - set(current))
    if unknown:
        raise SystemExit(f"fields not in SimulationConfig: {unknown}")
    base = {**added, **values}
    diff = {field_name: {"input": base[field_name], "h4a4": value} for field_name, value in overrides.items()
            if base[field_name] != value}
    flat = flat_cls(**{**added, **values, **overrides})
    config = flat.reconstruct_original_dataclass()
    config.__flat_config__ = flat
    return config, {"added_fields": added, "override_diff": diff}


def build_config(name, root, fields=None):
    return build_retained_input_config(name, CASES[name], root, {**operator_fields(), **(fields or {})})


def resolved_inputs(config):
    """Record the tables selected by the production path resolvers."""
    from frontier.execution_time_predictor.dsv4_measurement import dsv4_measurement_type
    from frontier.execution_time_predictor.dsv4_predictor import dsv4_input_path
    from frontier.execution_time_predictor.measurement_input_paths import (
        ENGINE_STEP_TABLE_STEMS, resolve_measurement_input_paths, resolve_training_file_paths,
    )

    tables, inputs, dummy, cc_types = {}, {}, {}, {}
    for role, cluster in config.get_clusters().items():
        replica = cluster.replica_config
        predictor = cluster.execution_time_predictor_config
        binding = dict(device=replica.device, model=replica.model_config.get_name(),
                       network_device=replica.network_device, cluster_type=role)
        paths = resolve_training_file_paths(predictor, **binding)
        # Record every configured input, including inputs whose family is inactive.
        inputs[role.name] = sorted({str(Path(path).resolve()) for path in paths.values() if path})
        dummy[role.name] = predictor.enable_dummy_mode
        family = resolve_measurement_input_paths(
            predictor, dsv4_measurement_type(replica.model_config), **binding,
        )
        consumed = {key: value for key, value in asdict(family).items()
                    if key in ("compute", "attention", "moe")}
        consumed["attention"] = dsv4_input_path(consumed["attention"])
        # kernel_gap.csv is the one table a run may leave out.
        if Path(paths["kernel_gap_input_file"]).exists():
            consumed["kernel_gap"] = paths["kernel_gap_input_file"]
        consumed.update({stem: paths[f"{stem}_input_file"] for stem in ENGINE_STEP_TABLE_STEMS})
        cc = cluster.cc_backend_config
        cc_types[role.name] = cc.get_name()
        if hasattr(cc, "summary_csv_path"):
            consumed["collectives"] = cc.summary_csv_path.format(
                profiling_data_dir=cc.profiling_data_dir.format(VLLM_VERSION=config.vllm_version),
                NETWORK_DEVICE=replica.network_device,
            )
        for owner, path in consumed.items():
            resolved = str(Path(path).resolve())
            tables.setdefault(resolved, []).append(f"{role.name}/{owner}")
        inputs[role.name] = sorted(set(inputs[role.name]) | {str(Path(path).resolve()) for path in consumed.values()})
    records = [{**table_record(path), "consumers": owners} for path, owners in sorted(tables.items())]
    return records, {
        "enable_dummy_mode": dummy,
        "cc_backend_types": cc_types,
        "resolved_inputs": inputs,
    }


def kv_admission(simulator, case):
    from frontier.types import ClusterType

    scheduler = simulator._global_scheduler.get_cluster_scheduler(ClusterType.DECODE)
    rows = {}
    for (replica_id, lane), replica in sorted(scheduler._replica_schedulers.items()):
        blocks = replica._kv_cache_manager.get_num_admission_blocks(
            int(replica._max_model_len), max_model_len=int(replica._max_model_len),
            max_in_flight_tokens=int(replica._config.max_tokens_in_batch),
        )
        pool = int(replica._config.num_blocks)
        rows[f"decode_replica{replica_id}_lane{lane}"] = {"num_blocks": pool, "admission_blocks_at_max_model_len": blocks,
                                                         "max_concurrency": pool / blocks}
    demands = {row["admission_blocks_at_max_model_len"] for row in rows.values()}
    [demand] = demands
    # Per-request block counts for which vLLM's two-decimal log reads the native concurrency
    # from the native pool; the simulated pool may differ (planner mode).
    pool, native_max_concurrency = case["num_blocks"], case["max_concurrency"]
    native = [b for b in range(1, pool + 1) if round(pool / b, 2) == native_max_concurrency]
    return {**rows, "native": native_max_concurrency, "native_admission_blocks": [min(native), max(native)],
            "status": "MATCH" if demand in native else "DIFFERS"}


def git_output(*arguments):
    return subprocess.run(["git", "-C", str(REPO), *arguments], capture_output=True,
                          text=True, check=True, timeout=GIT_TIMEOUT_S).stdout


def failure_batch(error):
    from frontier.entities import Batch
    trace = error.__traceback__
    found = None
    while trace is not None:
        batch = trace.tb_frame.f_locals.get("batch")
        if isinstance(batch, Batch):
            metadata = batch.decode_cuda_graph_metadata
            found = dict(batch_id=batch.id, role=batch._cluster_type.name,
                         request_ids=[request.id for request in batch.requests],
                         query_lengths=batch.num_tokens, context_lengths=batch.num_context_tokens,
                         request_is_decoding=batch.request_is_decoding,
                         graph_metadata=asdict(metadata) if metadata is not None else None)
        trace = trace.tb_next
    return found


def main(name, root, *, observe=True, fields=None):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)  # A warm run may have a pre-seeded cache.
    config, changes = build_config(name, root, fields)
    receipt = dict(
        status="STARTED", label="A10", case=name, run_root=str(root),
        source_commit=git_output("rev-parse", "HEAD").strip(),
        source_dirty_paths=git_output("status", "--porcelain", "--untracked-files=all", "--", "frontier", "data").splitlines(),
        python=sys.version.split()[0], input=str(CASES[name]["input"]),
        input_sha256=CASES[name]["input_sha256"], **changes,
        metrics_dir=str(config.metrics_config.output_dir), cache_dir=str(config.metrics_config.cache_dir),
        init_wall_s=None, run_wall_s=None,
    )

    def write():
        (root / "receipt.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n")

    write()
    observer = None
    receipt["observer_enabled"] = observe
    trace = Path(config.__flat_config__.trace_request_generator_config_trace_file)
    receipt["trace"] = {"path": str(trace), "sha256": sha256(trace)}
    phase = "initialization"
    started = time.monotonic()
    try:
        receipt["profiling_tables"], receipt["a1"] = resolved_inputs(config)
        write()
        if any(receipt["a1"]["enable_dummy_mode"].values()):
            raise ValueError(f"A10 requires non-dummy operator inputs: {receipt['a1']}")
        from frontier.utils.random import set_seeds
        from frontier.simulator import Simulator

        set_seeds(config.seed)
        started = time.monotonic()
        simulator = Simulator(config)
        receipt["init_wall_s"] = time.monotonic() - started
        receipt["kv_admission"] = kv_admission(simulator, CASES[name])
        receipt["metrics_dir"] = str(config.metrics_config.output_dir)
        receipt["status"] = "INITIALIZED"
        write()
        phase = "run"
        started = time.monotonic()
        if observe:
            from a10_observer import ForwardObserver
            observer = ForwardObserver(root)
            with observer:
                started = time.monotonic()
                simulator.run()
                run_wall_s = time.monotonic() - started
        else:
            simulator.run()
            run_wall_s = time.monotonic() - started
        receipt.update(status="FINISHED", run_wall_s=run_wall_s)
    except Exception as error:
        receipt.update(status="FAILED", error={"type": type(error).__name__, "message": str(error),
                                                "phase": phase, "batch": failure_batch(error)})
        receipt["init_wall_s" if phase == "initialization" else "run_wall_s"] = time.monotonic() - started
        raise
    finally:
        if observer is not None and (root / "collectives.json").exists():
            receipt["a11"] = observer.receipt()
        receipt["cache_files"] = cache_inventory(config.metrics_config.cache_dir)
        write()
    return receipt


def parse_field(argument):
    field_name, _, text = argument.partition("=")
    try:
        return field_name, json.loads(text)
    except json.JSONDecodeError:
        return field_name, text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("root", type=Path)
    parser.add_argument("--without-observer", action="store_true")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--without-ingress", action="store_true",
                        help="Set ingress and handoff delays to 0 (B28 configuration).")
    parser.add_argument("--field", action="append", default=[], metavar="NAME=VALUE",
                        help="Override any flat config field, using JSON or a string.")
    args = parser.parse_args(argv)
    fields = {"trace_request_generator_config_trace_file": str(args.trace.resolve())} if args.trace else {}
    if args.without_ingress:
        fields.update(request_ingress_delay_ms=0.0,
                      analytical_kv_cache_transfer_config_request_handoff_delay_ms=0.0)
    for argument in args.field:
        if "=" not in argument or not argument.partition("=")[0]:
            parser.error(f"--field requires NAME=VALUE, got {argument!r}")
        name, value = parse_field(argument)
        if name in fields:
            parser.error(f"field {name!r} given twice or also set through another option")
        fields[name] = value
    args.fields = fields
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args.case, args.root, observe=not args.without_observer, fields=args.fields)
