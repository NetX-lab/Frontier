"""Resolve retained input locations without reading the original task checkout."""

from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_ROOT.parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests/fixtures/vllm_versions/v0.28.0/dsv4_operator_costs"


def resolve_recorded_path(value, *, repo=REPO_ROOT, fixtures=FIXTURE_ROOT):
    """Keep external evidence paths and rebase recorded checkout inputs."""
    path = Path(value)
    parts = path.parts
    glm_task = "task_2026-10-15_glm53_dsv4_vllm028_h800"
    if glm_task in parts:
        suffix = parts[parts.index(glm_task) + 1:]
        if suffix == ("h200_mainline", "p2_32_profile", "package_02", "model", "config.json"):
            return repo / "data/config/models/deepseek-ai__DeepSeek-V4-Flash.json"
        if suffix and suffix[0] == "h3o_operator_costs":
            suffix = suffix[1:]
        return fixtures.joinpath(*suffix)
    if "task_2026-10-21_v4_grouped_nixl" in parts:
        return fixtures / "native_retention.md"
    if "glm53-dsv4-vllm028" in parts and "data" in parts:
        suffix = parts[parts.index("glm53-dsv4-vllm028") + 1:]
        return repo.joinpath(*suffix[suffix.index("data"):])
    return path if path.is_absolute() else repo / path
