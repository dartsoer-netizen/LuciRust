"""Small trees and repositories for the tests of the checks."""

from __future__ import annotations

import subprocess
from pathlib import Path


def write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def git(root: Path, *args: str) -> str:
    identity = ("-c", "user.name=ci", "-c", "user.email=ci@example.invalid")
    proc = subprocess.run(
        ["git", *identity, "-c", "commit.gpgsign=false", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def commit(root: Path, files: dict[str, str]) -> str:
    """Write `files`, commit the whole tree and return the commit. Starts the repository."""
    if not (root / ".git").exists():
        git(root, "init", "-q")
    write(root, files)
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", "tree")
    return git(root, "rev-parse", "HEAD")
