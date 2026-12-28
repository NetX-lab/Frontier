"""Centralized filesystem containment helpers for Frontier Studio."""

from __future__ import annotations

from pathlib import Path


def validate_safe_filename_token(value: str, field_name: str) -> str:
    """Reject NUL bytes and filenames exceeding POSIX's 255-byte component limit."""
    if "\x00" in value:
        raise ValueError(f"{field_name} must not contain NUL bytes.")
    if len(value.strip().encode("utf-8")) > 255:
        raise ValueError(f"{field_name} exceeds maximum filename length (255 bytes).")
    return value


def resolve_contained_path(raw: str | Path, root: Path) -> Path:
    """Resolve ``raw`` and verify it stays strictly within ``root.resolve()``.

    Raises ``ValueError`` before any existence/type probe when ``raw`` contains
    NUL bytes, triggers an ``OSError``/``RuntimeError`` (e.g. ``ENAMETOOLONG``
    or cyclic symlinks), or resolves outside ``root`` (including via symlinks).
    """
    text = str(raw)
    if "\x00" in text:
        raise ValueError("Path contains NUL byte.")
    candidate = Path(text)
    if any(len(part.encode("utf-8")) > 255 for part in candidate.parts):
        raise ValueError("Path component exceeds maximum filename length (255 bytes).")
    try:
        base = Path(root).resolve()
        joined = candidate if candidate.is_absolute() else (base / candidate)
        resolved = joined.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        detail = getattr(exc, "strerror", None) or str(exc)
        raise ValueError(f"Invalid path: {detail}") from exc
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise ValueError("Path escapes allowed root directory.") from exc
    return resolved


def resolve_contained_file(path: str | Path, root: Path) -> Path | None:
    """Return the resolved file path only if it stays within ``root`` and is a file."""
    try:
        resolved = resolve_contained_path(path, root)
        return resolved if resolved.is_file() else None
    except (ValueError, OSError, RuntimeError):
        return None


def resolve_contained_dir(path: str | Path, root: Path) -> Path | None:
    """Return the resolved directory path only if it stays within ``root`` and is a dir."""
    try:
        resolved = resolve_contained_path(path, root)
        return resolved if resolved.is_dir() else None
    except (ValueError, OSError, RuntimeError):
        return None
