"""Version selection and output defaults for profiling entry points."""

import argparse
from pathlib import Path
import sys

from frontier.config.vllm_versions import DEFAULT_VLLM_VERSION, VLLM_VERSIONS, profiling_data_dir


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


def add_vllm_version_argument(parser, *, required=False, default=DEFAULT_VLLM_VERSION):
    """Select a runtime, requiring an explicit label for specialized producers.

    Validate after parsing the whole command so a subparser can accept the flag
    too. Subparsers use SUPPRESS to preserve a label given before the command.
    """
    labels = tuple(VLLM_VERSIONS)
    if isinstance(default, str) and not default.strip():
        raise ValueError("--vllm_version default must not be empty")
    effective_default = (
        argparse.SUPPRESS
        if default is argparse.SUPPRESS
        else (None if required else default)
    )
    if required:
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
    orig_parse_known_args = parser.parse_known_args

    def parse_known_with_version(args=None, namespace=None):
        parsed, extras = orig_parse_known_args(args, namespace)
        _validate_parsed_version(parser, parsed, required=required, labels=labels)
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
    label = sys.argv[1] or DEFAULT_VLLM_VERSION
    if label not in VLLM_VERSIONS:
        raise SystemExit("Unknown vLLM version: " + label)
    print(label)
    print(Path(sys.argv[2]) / profiling_data_dir(label))


if __name__ == "__main__":
    main()
