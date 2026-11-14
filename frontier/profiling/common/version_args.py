"""Version selection and output defaults for profiling entry points."""

from pathlib import Path
import sys

from frontier.config.vllm_versions import DEFAULT_VLLM_VERSION, VLLM_VERSIONS, profiling_data_dir


def add_vllm_version_argument(parser, *, required=False, default=DEFAULT_VLLM_VERSION):
    """Select a runtime, requiring an explicit label for specialized producers.

    Validate after parsing the whole command so a subparser can accept the flag
    too. Subparsers use SUPPRESS to preserve a label given before the command.
    """
    labels = tuple(VLLM_VERSIONS)
    parser.add_argument("--vllm_version", choices=labels,
                        default=None if required else default,
                        help=("Required vLLM version being measured" if required else
                              "vLLM version being measured (default: %(default)s)"))
    if required:
        parse_args = parser.parse_args

        def parse_with_version(args=None, namespace=None):
            parsed = parse_args(args, namespace)
            if parsed.vllm_version is None:
                parser.error("--vllm_version is required; valid labels: " + ", ".join(labels))
            return parsed

        parser.parse_args = parse_with_version


def resolve_output_root(args, field="output_dir"):
    """Keep an explicit root; bind an omitted root to the selected version."""
    value = getattr(args, field)
    if value is None:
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
