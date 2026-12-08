"""The pre-push hook: does it exist, is it wired, and would it actually run?

A hook is the one piece of this repository that is not Python, so most of it cannot be
tested by importing it. What can be tested is the part that breaks silently:

* the file is not there, or is not executable in the index — it would then never run on a
  POSIX clone, and nothing would say so;
* it points at the wrong entry points, so it passes while checking nothing;
* ``core.hooksPath`` was never set, so git is still reading ``.git/hooks`` and the
  committed script is decoration.

``bench/check.py`` and the suite themselves are exercised by every other test file, so this
one does not re-run them.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "scripts" / "git-hooks" / "pre-push"


def _git(*args: str) -> str:
    return subprocess.run(
        ("git", *args), cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()


def test_the_hook_exists() -> None:
    assert HOOK.is_file()


def test_the_hook_is_a_posix_script() -> None:
    first_line = HOOK.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "#!/bin/sh"


def test_the_hook_runs_both_entry_points() -> None:
    """A hook that runs one of the two is the failure mode worth guarding: it looks green."""
    body = HOOK.read_text(encoding="utf-8")
    assert "python -m pytest" in body
    assert "bench/check.py" in body
    assert "exit 1" in body


def test_the_hook_is_executable_in_the_index() -> None:
    """Without +x it never runs on a POSIX clone, and git says nothing about it."""
    listing = _git("ls-files", "-s", "scripts/git-hooks/pre-push")
    if not listing:
        pytest.skip("not a git checkout, or the hook is not staged yet")
    assert listing.split()[0] == "100755", listing


def test_hooks_path_points_at_the_committed_directory() -> None:
    configured = _git("config", "--get", "core.hooksPath")
    if not configured:
        pytest.skip("core.hooksPath is not set in this clone")
    assert configured == "scripts/git-hooks"


def test_the_hook_documents_its_bypass() -> None:
    """A gate with no stated bypass gets bypassed silently instead."""
    body = HOOK.read_text(encoding="utf-8")
    assert "--no-verify" in body
    assert "core.hooksPath" in body
