"""CPU checks of linear-op producer: SP shared experts, TP sweep, identity, MLA shapes."""

from __future__ import annotations

import json
import os
import sys

import pytest

from frontier.profiling.common import runtime_identity
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.linear_op import main as linear_main
from frontier.profiling.linear_op.profiling_plan import (
    build_sequence_parallel_shared_expert_plan,
)

DSV4 = "deepseek-ai/DeepSeek-V4-Flash"
DEEPSEEK_V3 = "deepseek-v3"
SHARED_EXPERT_OPS = ["share_expert_up_proj", "share_expert_down_proj", "share_expert_act"]


@pytest.fixture(scope="module")
def dsv4_config() -> ModelConfig:
    return ModelConfig.from_model_name(DSV4)


@pytest.fixture(scope="module")
def v3_config() -> ModelConfig:
    return ModelConfig.from_model_name(DEEPSEEK_V3)


def _parse_args(monkeypatch, *argv: str):
    monkeypatch.setattr(sys, "argv", ["linear_op.main", *argv])
    return linear_main.parse_args()


def test_sequence_parallel_plan_replicates_full_shared_expert(dsv4_config):
    plan = build_sequence_parallel_shared_expert_plan(
        dsv4_config, attention_tp_size=8, attention_dp_size=4, expert_parallel_size=32
    )

    assert plan["tp_size"] == 1
    assert plan["enabled_ops"] == SHARED_EXPERT_OPS
    assert plan["padded_n_expanded_embd"] == 2048
    assert plan["sequence_parallel_moe_topology"] == {
        "attention_tp_size": 8,
        "attention_dp_size": 4,
        "expert_parallel_size": 32,
    }
    for contract in plan["typed_operator_contracts"].values():
        assert contract["operator_family_id"] == "share_expert"
        assert contract["tensor_parallel_mode"] == "replicated"
        assert contract["tensor_parallel_sizes"] == [1]
        assert contract["selected_tensor_parallel_size"] == 1
        assert contract["effective_ffn_width"] == 2048


@pytest.mark.parametrize(
    ("attention_tp", "attention_dp", "expert_parallel"),
    [(8, 1, 32), (1, 4, 32), (8, 4, 1)],
)
def test_sequence_parallel_plan_rejects_non_sequence_parallel_topology(
    dsv4_config, attention_tp, attention_dp, expert_parallel
):
    with pytest.raises(ValueError, match="resolves to attention_tp"):
        build_sequence_parallel_shared_expert_plan(
            dsv4_config,
            attention_tp_size=attention_tp,
            attention_dp_size=attention_dp,
            expert_parallel_size=expert_parallel,
        )


def test_sequence_parallel_plan_rejects_profile_without_replication():
    with pytest.raises(ValueError, match="does not replicate the shared expert"):
        build_sequence_parallel_shared_expert_plan(
            ModelConfig.from_model_name("llama3.1-8b"),
            attention_tp_size=8,
            attention_dp_size=4,
            expert_parallel_size=32,
        )


def test_dry_run_lists_tp_sweep_plans(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "linear_op.main",
            "--vllm_version",
            "v0.28.0",
            "--dry_run",
            "--models",
            DEEPSEEK_V3,
            "--num_tensor_parallel_workers",
            "1",
            "8",
            "--max_tokens",
            "8192",
            "--num_tokens_list",
            "1",
            "256",
            "8192",
        ],
    )
    linear_main.main()
    summary = json.loads(capsys.readouterr().out)

    model = summary["models"][DEEPSEEK_V3]
    assert model["attention_family"] == "latent_mla_attention"
    assert model["quantization"] == {"quant_method": "fp8", "weight_block_size": [128, 128]}
    assert model["profiled_steps"] == 6
    tp1, tp8 = model["plans"]
    assert (tp1["tp_size"], tp8["tp_size"]) == (1, 8)
    assert tp8["operator_contracts"]["attn_pre_proj"]["tensor_parallel_mode"] == "attention_tp"
    assert tp8["operator_contracts"]["mlp_up_proj"]["effective_ffn_width"] == 18432
    assert tp8["operator_contracts"]["share_expert_up_proj"]["selected_tensor_parallel_size"] == 8


def test_revisions_must_be_given_together(monkeypatch):
    with pytest.raises(SystemExit):
        _parse_args(monkeypatch, "--vllm_version", "v0.28.0", "--dry_run", "--source_revision", "abc")


def test_rows_keep_only_backends_of_their_operators(v3_config):
    result = {
        "time_stats": {
            "attn_pre_proj": {"median": 1.0},
            "attn_post_proj": {"median": 2.0},
            "input_layernorm": {"median": 3.0},
        },
        "num_tokens": 64,
        "num_tensor_parallel_workers": 8,
        "n_embd": 6144,
        "padded_n_embd": 6144,
        "linear_backends": {
            "attn_pre_proj": ["CutlassFp8BlockScaledMMKernel"],
            "attn_post_proj": ["DeepGemmFp8BlockScaledMMKernel"],
        },
    }

    sharded, replicated = linear_main._materialize_profile_result_rows(
        result,
        measurement_type="CUDA_EVENT",
        should_split=True,
        replicated_op_names={"input_layernorm"},
        model_config=v3_config,
    )

    assert json.loads(sharded["linear_backends"]) == result["linear_backends"]
    assert "linear_backends" not in replicated
    assert replicated["num_tensor_parallel_workers"] == 1


def test_restrict_to_plan_operators_drops_context_modules():
    plan = {"enabled_ops": SHARED_EXPERT_OPS}
    stats = {name: {"median": 1.0} for name in [*SHARED_EXPERT_OPS, "mlp_up_proj"]}

    restricted = linear_main._restrict_to_plan_operators({"time_stats": stats}, plan)
    assert list(restricted["time_stats"]) == SHARED_EXPERT_OPS

    with pytest.raises(RuntimeError, match="lacks planned operators"):
        linear_main._restrict_to_plan_operators(
            {"time_stats": {"share_expert_up_proj": {}}}, plan
        )


def test_runtime_identity_columns_match_model_config(monkeypatch, v3_config):
    monkeypatch.setattr(runtime_identity, "collect_device_identity", lambda: ("NVIDIA H800", "sm90"))
    monkeypatch.setattr(
        runtime_identity, "collect_runtime_versions", lambda: {"vllm": "0.28.0", "torch": "2.10"}
    )
    args = _parse_args(
        monkeypatch,
        "--vllm_version",
        "v0.28.0",
        "--dry_run",
        "--source_revision",
        "f01a1d7",
        "--model_config_revision",
        "082a2aa294ad5f4056895c42b297b4af24703384",
    )
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        [{"num_tokens": 1, "quant_signature": v3_config.get_quant_signature()}]
    )

    attached = linear_main._attach_runtime_identity(frame, args, DEEPSEEK_V3, v3_config)

    row = attached.iloc[0]
    assert row["model_config_sha256"] == runtime_identity.file_sha256(
        runtime_identity.model_config_json_path(DEEPSEEK_V3)
    )
    assert row["schema_version"] == linear_main.LINEAR_OP_SCHEMA_VERSION
    assert row["weight_source"] == "dummy"
    assert row["graph_mode"] == "eager"
    assert json.loads(row["parallel_groups"]) == {"engine_tensor_parallel": 1}
    assert set(runtime_identity.IDENTITY_COLUMNS) <= set(attached.columns)


def test_mla_attention_linear_ops_shapes_on_cpu(v3_config):
    """Build the MLA projections with vLLM's CPU kernels and run one forward."""

    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("CPU shape check; GPU runs exercise the CUDA kernels")
    os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
    pytest.importorskip("vllm")
    import contextlib

    import frontier.profiling.common.parallel_utils.tensor_parallel_layers as layers
    from frontier.profiling.common.cuda_timer import CudaTimer
    from frontier.profiling.linear_op.linear_op_impl import build_linear_op_attention_module
    from frontier.profiling.linear_op.mla_attention import MlaAttentionLinearOps

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(torch.cuda, "current_device", lambda: "cpu")
            patch.setattr(
                layers,
                "_run_unquantized_gemm",
                lambda layer, x, weight, bias: torch.nn.functional.linear(x, weight, bias),
            )
            module = build_linear_op_attention_module(v3_config, 8, None, True)
            for submodule in module.modules():
                for name, value in list(vars(submodule).items()):
                    if isinstance(value, CudaTimer):
                        setattr(submodule, name, contextlib.nullcontext())
            with torch.no_grad():
                output = module(torch.randn(5, 7168), torch.arange(5))
    finally:
        torch.set_default_dtype(previous_dtype)

    assert isinstance(module, MlaAttentionLinearOps)
    shapes = {name: tuple(param.shape) for name, param in module.named_parameters()}
    assert shapes["fused_qkv_a_proj.weight"] == (1536 + 512 + 64, 7168)
    assert shapes["q_b_proj.weight"] == (128 * 192 // 8, 1536)
    assert shapes["o_proj.weight"] == (7168, 128 * 128 // 8)
    assert module.rotary_emb.is_neox_style is True
    assert module.rotary_emb.rotary_dim == 64
    assert tuple(output.shape) == (5, 7168)


class _DummyTensor:
    def __init__(self, value: float, shape: tuple[int, ...] = (2, 16)) -> None:
        self.value = value
        self.shape = shape

    def __add__(self, other):
        if isinstance(other, _DummyTensor):
            return _DummyTensor(self.value + other.value, self.shape)
        return _DummyTensor(self.value + other, self.shape)

    def __mul__(self, other):
        if isinstance(other, _DummyTensor):
            return _DummyTensor(self.value * other.value, self.shape)
        return _DummyTensor(self.value * other, self.shape)


class _DummyNorm:
    def __init__(self) -> None:
        self.calls: list[tuple[object, object]] = []

    def __call__(self, hidden_states, residual=None):
        self.calls.append((hidden_states, residual))
        if residual is None:
            return hidden_states + 1
        return hidden_states + 1, residual + 2


def _import_linear_op_impl(monkeypatch):
    try:
        import torch  # noqa: F401
    except ImportError:
        from types import ModuleType, SimpleNamespace

        fake_torch = ModuleType("torch")
        fake_torch.__path__ = []
        fake_nn = ModuleType("torch.nn")
        fake_nn.__path__ = []
        fake_functional = ModuleType("torch.nn.functional")
        fake_init = ModuleType("torch.nn.init")
        fake_init.xavier_normal_ = lambda *a, **k: None
        fake_init.xavier_uniform_ = lambda *a, **k: None
        fake_init.zeros_ = lambda *a, **k: None
        fake_parameter_mod = ModuleType("torch.nn.parameter")
        fake_distributed = ModuleType("torch.distributed")
        fake_autograd = ModuleType("torch.autograd")
        fake_autograd.Function = type("Function", (), {})
        fake_profiler = ModuleType("torch.profiler")

        class _Module:
            def __init__(self, *args, **kwargs):
                pass

        class _Parameter:
            def __init__(self, data, requires_grad=True):
                self.data = data
                self.requires_grad = requires_grad

        fake_nn.Module = _Module
        fake_nn.Linear = _Module
        fake_nn.LayerNorm = _Module
        fake_nn.GELU = _Module
        fake_nn.ReLU = _Module
        fake_nn.Parameter = _Parameter
        fake_parameter_mod.Parameter = _Parameter
        fake_nn.parameter = fake_parameter_mod
        fake_nn.functional = fake_functional
        fake_nn.init = fake_init
        fake_torch.nn = fake_nn
        fake_torch.distributed = fake_distributed
        fake_torch.autograd = fake_autograd
        fake_torch.profiler = fake_profiler
        fake_torch.Tensor = object
        fake_torch.dtype = object
        fake_torch.float16 = "float16"
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float32 = "float32"
        fake_torch.int32 = "int32"
        fake_torch.int64 = "int64"
        fake_torch.uint8 = "uint8"
        fake_torch.inference_mode = lambda: (lambda fn: fn)
        fake_torch.cuda = SimpleNamespace(
            is_available=lambda: False,
            current_device=lambda: 0,
            synchronize=lambda: None,
        )
        fake_torch.version = SimpleNamespace(cuda="12.8", hip=None)

        for mod_name, mod_obj in (
            ("torch", fake_torch),
            ("torch.nn", fake_nn),
            ("torch.nn.functional", fake_functional),
            ("torch.nn.init", fake_init),
            ("torch.nn.parameter", fake_parameter_mod),
            ("torch.distributed", fake_distributed),
            ("torch.autograd", fake_autograd),
            ("torch.profiler", fake_profiler),
        ):
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    import importlib

    return importlib.import_module("frontier.profiling.linear_op.linear_op_impl")


def test_gpt_block_forward_handles_non_none_residual_without_add_profiling(monkeypatch):
    """Both GPTBlock residual paths enter nullcontext safely when _profile_add=False."""
    import contextlib

    before_modules = set(sys.modules)
    try:
        linear_op_impl = _import_linear_op_impl(monkeypatch)
        block = object.__new__(linear_op_impl.GPTBlock)
        block._attn_enabled = True
        block._ffn_enabled = True
        block._profile_add = False
        block.input_layernorm_timer = contextlib.nullcontext()
        block.post_attention_layernorm_timer = contextlib.nullcontext()
        block.input_layernorm = _DummyNorm()
        block.post_attention_layernorm = _DummyNorm()
        block.attn = lambda *, positions, hidden_states: hidden_states * 2
        block._maybe_pad_tensor = lambda tensor: tensor
        block._forward_ffn = lambda hidden_states: hidden_states + 3

        positions = _DummyTensor(0.0)
        hidden = _DummyTensor(1.0)
        residual = _DummyTensor(4.0)

        out_with_post, res_with_post = block._forward_with_post_attn_norm(
            positions, hidden, residual
        )
        assert out_with_post.value == ((1.0 + 1.0) * 2.0 + 1.0) + 3.0
        assert res_with_post.value == (4.0 + 2.0) + 2.0

        out_without_post, res_without_post = block._forward_without_post_attn_norm(
            positions, hidden, residual
        )
        normed_hidden = 1.0 + 1.0
        attn_out = normed_hidden * 2.0
        ffn_out = normed_hidden + 3.0
        res_out = 4.0 + 2.0
        assert out_without_post.value == attn_out + ffn_out + res_out
        assert res_without_post.value == res_out
    finally:
        for mod_name in sorted(
            [
                name
                for name in list(sys.modules)
                if name not in before_modules
                and (
                    name == "torch"
                    or name.startswith("torch.")
                    or name == "frontier.profiling"
                    or name.startswith("frontier.profiling.")
                )
            ],
            key=len,
            reverse=True,
        ):
            sys.modules.pop(mod_name, None)
            if "." in mod_name:
                parent_name, child_attr = mod_name.rsplit(".", 1)
                parent_mod = sys.modules.get(parent_name)
                if parent_mod is not None and child_attr in parent_mod.__dict__:
                    del parent_mod.__dict__[child_attr]
