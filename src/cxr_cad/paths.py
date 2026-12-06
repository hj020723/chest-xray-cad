"""Resolve repository paths independently of the working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def report_path(path: Path) -> str:
    """Keep repository paths portable and omit external directory names."""
    resolved = path.resolve()
    if resolved.is_relative_to(ROOT):
        return resolved.relative_to(ROOT).as_posix()
    return resolved.name
