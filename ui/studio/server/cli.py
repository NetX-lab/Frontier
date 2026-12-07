"""CLI entry point for `frontier-ui`."""

from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

import uvicorn

from ui.studio.server.app import create_app


def _detect_repo_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "frontier").is_dir() and (cwd / "examples").is_dir():
        return cwd
    pkg_ancestor = Path(__file__).resolve().parents[3]
    if (pkg_ancestor / "frontier").is_dir():
        return pkg_ancestor
    return cwd


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="frontier-ui",
        description="Launch Frontier Studio: Prometheus-style telemetry explorer & schema-driven runner.",
    )
    parser.add_argument(
        "--outputs-dir",
        default="outputs",
        help="Path to Frontier simulation outputs/ directory (default: outputs)",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Path to Frontier repository root (auto-detected if omitted)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Bind port (default: 8080)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open a browser tab automatically",
    )
    args = parser.parse_args(argv)

    repo_root = _detect_repo_root(args.repo_root)
    outputs_path = Path(args.outputs_dir)
    if not outputs_path.is_absolute():
        cwd_candidate = (Path.cwd() / outputs_path).resolve()
        if args.outputs_dir != "outputs" or cwd_candidate.exists():
            outputs_path = cwd_candidate
        else:
            outputs_path = (repo_root / outputs_path).resolve()

    app = create_app(outputs_dir=outputs_path, repo_root=repo_root)

    url = f"http://{args.host}:{args.port}"
    print(f"[frontier-ui] Serving Frontier Studio at {url}")
    print(f"[frontier-ui] Indexing outputs from {outputs_path}")

    if not args.no_open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
