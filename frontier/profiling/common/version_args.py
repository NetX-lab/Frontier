"""Version selection and output defaults for profiling entry points."""

import argparse
from pathlib import Path
import sys

from frontier.config.vllm_versions import VLLM_VERSIONS, profiling_data_dir


def _validate_parsed_version(
    parser: argparse.ArgumentParser,
    parsed: argparse.Namespace,
    *,
    required: bool,
    labels: tuple[str, ...],
) -> None:
    """Validate the resolved vLLM version after parent and subparser arguments merge."""
    value = getattr(parsed, "vllm_version", None)
    if isinstance(value, str):
        if not value.strip():
            parser.error("--vllm_version must not be empty; valid labels: " + ", ".join(labels))
        if value not in labels:
            parser.error(f"Unknown vLLM version {value!r}; valid labels: " + ", ".join(labels))
    if required and value is None:
        parser.error("--vllm_version is required; valid labels: " + ", ".join(labels))


def add_allow_unverified_runtime_argument(parser, *, default=False):
    """Register ``--allow_unverified_runtime`` with optional SUPPRESS propagation."""
    parser.add_argument(
        "--allow_unverified_runtime",
        "--allow-unverified-runtime",
        dest="allow_unverified_runtime",
        action="store_true",
        default=default,
        help=(
            "Quarantine failed runtime/provenance checks into *.unverified_debug.json "
            "outside data/profiling/vllm/ instead of failing closed. Production "
            "CSV/JSON artifacts are suppressed."
        ),
    )


def add_vllm_version_argument(parser, *, required=True, default=None):
    """Select a runtime, requiring an explicit label unless overridden.

    Validate after parsing the whole command so a subparser can accept the flag
    too. Subparsers use SUPPRESS to preserve a label given before the command.
    """
    labels = tuple(VLLM_VERSIONS)
    if isinstance(default, str) and not default.strip():
        raise ValueError("--vllm_version default must not be empty")
    effective_required = False if default is argparse.SUPPRESS else required
    effective_default = (
        argparse.SUPPRESS
        if default is argparse.SUPPRESS
        else (None if effective_required else default)
    )
    if effective_required:
        help_text = "Required vLLM version being measured"
    elif effective_default in (argparse.SUPPRESS, None):
        help_text = "vLLM version being measured"
    else:
        help_text = "vLLM version being measured (default: %(default)s)"
    parser.add_argument(
        "--vllm_version",
        "--vllm-version",
        dest="vllm_version",
        choices=labels,
        default=effective_default,
        help=help_text,
    )
    add_allow_unverified_runtime_argument(
        parser,
        default=argparse.SUPPRESS if default is argparse.SUPPRESS else False,
    )
    orig_parse_known_args = parser.parse_known_args

    def parse_known_with_version(args=None, namespace=None):
        parsed, extras = orig_parse_known_args(args, namespace)
        _validate_parsed_version(parser, parsed, required=effective_required, labels=labels)
        return parsed, extras

    parser.parse_known_args = parse_known_with_version


def resolve_output_root(args, field="output_dir"):
    """Keep an explicit root; bind an omitted root to the selected version."""
    value = getattr(args, field)
    if value is None:
        if args.vllm_version is None:
            raise ValueError("Either --output_dir or --vllm_version must be set")
        value = profiling_data_dir(args.vllm_version)
        setattr(args, field, value)
    return value


def main():
    """Print the selected label and repository-relative data root for wrappers."""
    if len(sys.argv) < 3:
        raise SystemExit(
            "Usage: python -m frontier.profiling.common.version_args <vllm_version> <repo_root>"
        )
    label = sys.argv[1]
    if not label.strip():
        raise SystemExit("Missing vLLM version; valid labels: " + ", ".join(VLLM_VERSIONS))
    if label not in VLLM_VERSIONS:
        raise SystemExit("Unknown vLLM version: " + label)
    print(label)
    print(Path(sys.argv[2]) / profiling_data_dir(label))


if __name__ == "__main__":
    main()
