"""H4a-4: run a native reference's Frontier input on the step-cost path and record what was changed.

    python h4a4_driver.py <case> <output root> [field=value ...]
    # case: native06 (H800 P0), p2_32 or p2_64 (H200 P2); each field=value sets one flat field (JSON or string)

The input is the reference's retained flat config (case/inputs/frontier.json, digest pinned in CASES).
The driver rebuilds SimulationConfig from it through the existing flat dataclass, applies only
the BINDING and case overrides and new output paths, compares the decode KV admission with vLLM's
logged maximum concurrency, and runs the simulator. receipt.json records the source commit, the
override diff, the fields the current code adds with their defaults, and the KV admission check.
"""
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import MISSING, replace
from pathlib import Path

from tests.integration.dsv4_operator_costs.recorded_paths import resolve_recorded_path

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPT_ROOT.parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests/fixtures/vllm_versions/v0.28.0/dsv4_operator_costs"
TASK = FIXTURE_ROOT
REPO = REPO_ROOT
H200 = TASK / "h200_mainline"
ATTENTION_FIELD = "random_forrest_execution_time_predictor_config_atten_input_file"


def table_case(table, **case):
    """A case priced by a diagnostic step-cost table, which the driver selects explicitly.

    The tables are never in the default profiling path (ADR 0002). The loader reads the table beside
    the resolved attention input and accepts one topology per directory; attention.csv itself is not read.
    """
    return dict(case, table=table, overrides={ATTENTION_FIELD: str(table.parent / "attention.csv")})


# num_blocks and max_concurrency are the reference's vLLM values: serving/rank*.json inventory.cache.num_blocks and
# "Maximum concurrency for 7,168 tokens per request: X" in server.log, equal on every node of both roles.
CASES = {
    "native06": table_case(
        TASK / "h4a_p0_diagnostic/step_cost/dsv4_step_cost.json",
        input=TASK / "v4_p0_native_20261021/candidate_h800_p0_06/case/inputs/frontier.json",
        input_sha256="747a08e5da6759f8189d29b2c8419ab48eb215ac2db4a2596af4f1d15ef34897",
        num_blocks=54740, max_concurrency=18.59),
    "p2_32": table_case(
        H200 / "diagnostic/step_cost_attn_dp2/dsv4_step_cost.json",
        input=H200 / "p2_32_reference/package_01/case/inputs/frontier.json",
        input_sha256="5ff79a515c470f3ea537c9b96777a805352660ec262ab00f018e49504cd88b43",
        num_blocks=109934, max_concurrency=37.34),
    "p2_64": table_case(
        H200 / "diagnostic/step_cost_attn_dp4/dsv4_step_cost.json",
        input=H200 / "p2_64_reference/package_01/case/inputs/frontier.json",
        input_sha256="3aac0a3f6b829a478b4a350614722d386398271d5eb0cf670299bc9a533c8cf4",
        num_blocks=112914, max_concurrency=38.35),
}

# Design section 5 (KV binding) and the H4a-2 role inheritance; output paths are new.
BINDING = {
    "vllm_v1_scheduler_config_num_blocks_mode": "explicit",
    "replica_config_attention_backend": "FLASHMLA_SPARSE_DSV4",
    "replica_config_kv_cache_dtype": "fp8",
    "replica_config_indexer_kv_cache_dtype": "fp8",
    # Per-step ledger: 64 MB for 3 requests of 4 tokens in the H4a-2 probe.
    "metrics_config_store_frontier_stage_batch_ledger": False,
    # The V4 idle-forward guard accepts only eager idle forwards. On the step-cost path the
    # graph mode is not a pricing input: the decode entries were measured on native graph
    # steps, and idle forwards, sklearn models and kernel-only tables are not used.
    "decode_cuda_graph_mode": "none",
}


def outputs(root, name):
    return {
        "metrics_config_output_dir": str(root / "metrics"),
        "metrics_config_cache_dir": str(root / "cache"),
        "metrics_config_run_id": f"h4a4_{name}_step_cost",
        "measured_cc_backend_config_cache_dir": str(root / "cc_cache"),
    }


def migrate_flat_values(values, fields):
    """Apply the GLM schema map's added and removed keys to retained flat inputs."""
    from tests.e2e.refactor_fidelity.config_schema_maps import GLM_00D7E15A

    schema = replace(GLM_00D7E15A, changed_defaults=(), templates=(), files=())
    reference = {"sys_arch": values["sys_arch"]}
    merged = {**values, **fields}

    def parent_of(path):
        parent = reference
        for key in path.strip("/").split("/")[:-1]:
            parent = parent.setdefault(key, {})
        return parent

    for entry in schema.added:
        parent_of(entry.path)
    for entry in schema.removed:
        parent_of(entry.path)
        if entry.flat_field not in merged:
            continue
        component = entry.path.strip("/").split("/")[-2]
        selected_type = merged.get(component + "_type")
        if selected_type is not None and not entry.flat_field.startswith(selected_type + "_" + component + "_"):
            continue
        parent = parent_of(entry.path)
        leaf = entry.path.rsplit("/", 1)[-1]
        parent[leaf] = merged[entry.flat_field]
        if entry.active_when is not None:
            key, _ = entry.active_when
            prefix = entry.flat_field.removesuffix(leaf)
            parent[key] = merged[prefix + key]
    migrated = schema.migrate(reference)
    values, fields = dict(values), dict(fields)
    for entry in schema.added:
        if entry.sys_arch is None or entry.sys_arch == values["sys_arch"]:
            parent = migrated
            for key in entry.path.strip("/").split("/"):
                parent = parent[key]
            values[entry.flat_field] = parent
    for entry in schema.removed:
        values.pop(entry.flat_field, None)
        fields.pop(entry.flat_field, None)
    for entry in (*GLM_00D7E15A.templates, *GLM_00D7E15A.files):
        for key, value in values.items():
            if (key == entry.field or key.endswith("_" + entry.field)) and value == entry.old:
                values[key] = entry.new
    return values, fields


def build_config(name, case, root, fields):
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
    overrides = {**BINDING, "vllm_v1_scheduler_config_num_blocks": case["num_blocks"], **case["overrides"],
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


def step_cost_table(case, fields):
    """The table the loader reads: dsv4_step_cost.json beside the attention input."""
    return Path({**case["overrides"], **fields}[ATTENTION_FIELD]).parent / "dsv4_step_cost.json"


def parse_field(argument):
    field_name, _, text = argument.partition("=")
    try:
        return field_name, json.loads(text)
    except json.JSONDecodeError:
        return field_name, text


def main(name, root, fields):
    case = CASES[name]
    root.mkdir(parents=True, exist_ok=True)
    from frontier.utils.random import set_seeds

    config, changes = build_config(name, case, root, fields)
    table = step_cost_table(case, fields)
    receipt = {
        "status": "STARTED", "label": "DIAGNOSTIC", "case": name,
        "source_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                        capture_output=True, text=True, check=True).stdout.strip(),
        "source_dirty_paths": subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "frontier", "data"],
                                             capture_output=True, text=True, check=True).stdout.splitlines(),
        "input": str(case["input"]), "input_sha256": case["input_sha256"],
        "step_cost_table": str(table),
        "step_cost_table_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
        "python": sys.version.split()[0], **changes,
    }
    write = lambda: (root / "receipt.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n")
    write()
    set_seeds(config.seed)
    from frontier.simulator import Simulator

    simulator = Simulator(config)
    receipt["kv_admission"] = kv_admission(simulator, case)
    write()
    started = time.monotonic()
    simulator.run()
    receipt.update(status="FINISHED", run_wall_s=time.monotonic() - started,
                   metrics_dir=str(config.metrics_config.output_dir))
    write()


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in CASES or not all("=" in a for a in sys.argv[3:]):
        raise SystemExit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]), dict(parse_field(a) for a in sys.argv[3:]))
