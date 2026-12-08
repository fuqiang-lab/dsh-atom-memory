"""The P0a scoring entry point must distinguish "not measured" from "passed".

The gate has never run, because ``eval-v0`` does not exist. That is a fact about the project,
not a defect in the scorer — but a scorer that exited 0 without a dataset would turn it into
a silent pass, which is exactly the failure mode every other gate in this repo was written to
avoid. So the exit codes are the subject here.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCORE = ROOT / "bench" / "eval" / "score.py"


def _module():
    spec = importlib.util.spec_from_file_location("eval_score", SCORE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_eval_set_is_not_a_pass(tmp_path: Path, capsys) -> None:
    """Exit 2, and the message says what is missing rather than blaming the extractor."""
    code = _module().main([str(tmp_path / "eval-v0.json")])
    captured = capsys.readouterr()

    assert code == 2
    assert "does not exist" in captured.err
    assert "not measured" in captured.err


def test_an_invalid_eval_set_is_not_scored(tmp_path: Path, capsys) -> None:
    """A set that fails validation would score against labels nobody can verify."""
    payload = {
        "eval_set": "eval-bad",
        "frozen": False,
        "sessions": [],
        "labels": [],
        "contradiction_pairs": [],
    }
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    code = _module().main([str(path)])
    captured = capsys.readouterr()

    assert code == 2
    assert "not usable" in captured.err


def test_a_missing_side_llm_is_exit_three_not_one(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """``3`` exists so "we could not measure" cannot be read as a failed gate."""
    monkeypatch.delenv("AMS_SIDE_LLM_ENDPOINT", raising=False)
    monkeypatch.delenv("AMS_SIDE_LLM_MODEL", raising=False)
    module = _module()

    # Validation is exercised elsewhere; this test is about the branch after it, so the
    # checks that need a 20-session fixture are stubbed out.
    monkeypatch.setattr(module, "validate", lambda *a, **k: [])
    monkeypatch.setattr(module, "load", lambda path: type("E", (), {"sessions": [], "name": "x"})())

    path = tmp_path / "eval.json"
    path.write_text("{}", encoding="utf-8")

    code = module.main([str(path), "--root", str(tmp_path)])
    captured = capsys.readouterr()

    assert code == 3
    assert "cannot measure" in captured.err


def test_an_invalid_set_is_rejected_before_asking_for_a_model(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Do not demand an API key in order to reject a malformed file."""
    monkeypatch.delenv("AMS_SIDE_LLM_ENDPOINT", raising=False)
    monkeypatch.delenv("AMS_SIDE_LLM_MODEL", raising=False)

    payload = {"eval_set": "eval-tiny", "sessions": [], "labels": [], "contradiction_pairs": []}
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    code = _module().main([str(path), "--root", str(tmp_path)])
    captured = capsys.readouterr()

    assert code == 2
    assert "not usable" in captured.err
    assert "cannot measure" not in captured.err


def test_the_scorer_reuses_the_library_score_function() -> None:
    """A second scoring implementation would let the gate and the report disagree."""
    body = SCORE.read_text(encoding="utf-8")
    assert "from ams.bench import" in body
    assert "score(" in body
    assert "load_eval_set" in body


def test_prompt_version_is_read_from_the_extractor() -> None:
    module = _module()
    from ams.extract import EXTRACT_PROMPT_VERSION

    assert module._prompt_version() == EXTRACT_PROMPT_VERSION
    assert EXTRACT_PROMPT_VERSION != "extract_v1", (
        "the prompt changed when related_projects was added, and a report that cites the old"
        " version is not comparable with one produced before"
    )
