"""CLI entry point for `frontier-ui`."""

from __future__ import annotations

import argparse
import ipaddress
import os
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


def is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower().strip("[]")
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def format_browser_url(host: str, port: int) -> str:
    cleaned = host.strip().strip("[]")
    if cleaned in {"", "0.0.0.0", "::"}:
        display_host = "127.0.0.1"
    elif ":" in cleaned:
        display_host = f"[{cleaned}]"
    else:
        display_host = cleaned
    return f"http://{display_host}:{port}"


def build_allowed_origins(host: str, port: int) -> list[str]:
    origins = [
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
        "http://127.0.0.1:5174",
        "http://localhost:5174",
    ]
    browser_origin = format_browser_url(host, port)
    if browser_origin not in origins:
        origins.append(browser_origin)
    return list(dict.fromkeys(origins))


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
        help="Bind host (default: 127.0.0.1). Non-loopback binds require --allow-remote and --auth-token.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Bind port (default: 8080)",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Explicit opt-in required to bind --host to a non-loopback interface.",
    )
    parser.add_argument(
        "--auth-token",
        default=None,
        help="Bearer token for /api/* requests (defaults to FRONTIER_STUDIO_AUTH_TOKEN; required with --allow-remote).",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open a browser tab automatically",
    )
    args = parser.parse_args(argv)

    auth_token = (args.auth_token or os.environ.get("FRONTIER_STUDIO_AUTH_TOKEN") or "").strip() or None
    remote_bind = not is_loopback_host(args.host)
    if remote_bind and (not args.allow_remote or not auth_token):
        parser.error(
            f"Refusing to bind non-loopback host '{args.host}' without explicit "
            "--allow-remote and --auth-token (or FRONTIER_STUDIO_AUTH_TOKEN)."
        )

    repo_root = _detect_repo_root(args.repo_root)
    outputs_path = Path(args.outputs_dir)
    if not outputs_path.is_absolute():
        cwd_candidate = (Path.cwd() / outputs_path).resolve()
        if args.outputs_dir != "outputs" or cwd_candidate.exists():
            outputs_path = cwd_candidate
        else:
            outputs_path = (repo_root / outputs_path).resolve()

    app = create_app(
        outputs_dir=outputs_path,
        repo_root=repo_root,
        allowed_origins=build_allowed_origins(args.host, args.port),
        auth_token=auth_token,
        allow_remote=bool(args.allow_remote),
    )

    url = format_browser_url(args.host, args.port)
    print(f"[frontier-ui] Serving Frontier Studio at {url} (bound to {args.host}:{args.port})")
    print(f"[frontier-ui] Indexing outputs from {outputs_path}")

    if not args.no_open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
