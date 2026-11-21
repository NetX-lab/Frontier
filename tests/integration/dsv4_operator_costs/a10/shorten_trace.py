"""Write the shortened canonical trace used by the A10 short-run checks."""

import argparse
import csv
from itertools import islice
from pathlib import Path

from a10_common import load_module, sha256

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
h4a4 = load_module("h4a4_gate", SCRIPT_ROOT / "h4a_p0_diagnostic/h4a4_gate.py")
DEFAULT_SOURCE = h4a4.TRACE / "trace.csv"
REQUEST_COUNT = 16
SHORT_DECODE_TOKENS = "8"


def write_short_trace(source, output):
    source = Path(source).resolve()
    output = Path(output).resolve()
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"trace has no header: {source}")
        required = {"arrived_at", "num_prefill_tokens", "num_decode_tokens"}
        missing = sorted(required.difference(reader.fieldnames))
        if missing:
            raise ValueError(f"trace is missing columns {missing}: {source}")
        rows = list(islice(reader, REQUEST_COUNT))
    if len(rows) != REQUEST_COUNT:
        raise ValueError(f"trace has {len(rows)} rows, expected at least {REQUEST_COUNT}: {source}")
    for row in rows:
        row["num_decode_tokens"] = SHORT_DECODE_TOKENS
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="scratch path for the shortened trace")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help=f"source trace (default: {DEFAULT_SOURCE})")
    args = parser.parse_args(argv)
    output = write_short_trace(args.source, args.output)
    print(f"source={Path(args.source).resolve()}")
    print(f"output={output}")
    print(f"rows={REQUEST_COUNT}")
    print(f"sha256={sha256(output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
