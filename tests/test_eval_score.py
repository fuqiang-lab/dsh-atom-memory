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

from ams.blocks import segment_session
from ams.evalset import encode_source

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


# ------------------------------------------------------------- the success path


SENTENCE = "{subject} 当前状态记为 {object}，来源是第 {index} 轮复盘记录。"

STRATA_CYCLE = (
    "normal",
    "normal",
    "correction",
    "normal",
    "blocked",
    "contradiction",
    "normal",
    "long",
    "adversarial",
    "normal",
)
PER_SESSION = 15
SESSIONS = 20


def _fixture(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A 20-session, 300-label eval set that passes validation.

    Generated rather than checked in: it is not an eval set, it is a fixture for the
    measurement tool. ``docs/评估集规范.md`` requires the real labels to be human, and a
    generated set that looked like one would be worse than no set at all.
    """
    sessions, labels, truth = [], [], {}
    files = tmp_path / "sessions"
    files.mkdir(parents=True)

    for session_index in range(SESSIONS):
        session_id = f"sess{session_index:04d}"
        layer = STRATA_CYCLE[session_index % len(STRATA_CYCLE)]
        sentences = [
            SENTENCE.format(subject=f"主题{index}", object=f"状态{index}", index=index)
            for index in range(PER_SESSION)
        ]
        body = "\n\n### User\n\n".join(sentences)
        text = (
            f"# Session {session_id}\n\nproject: p1\n\n## 轮次 1\n\n### User\n\n{body}\n"
        )
        path = files / f"{session_id}.md"
        path.write_text(text, encoding="utf-8")

        blocks = segment_session(text, session_id, file_path=f"sessions/{session_id}.md")
        ranges = {block.block_id: (block.char_start, block.char_end) for block in blocks}
        sessions.append(
            {
                "session_id": session_id,
                "file": f"sessions/{session_id}.md",
                "layer": layer,
                "adversarial": ["negation"] if layer == "adversarial" else [],
                "notes": "",
            }
        )
        for index, sentence in enumerate(sentences):
            block = next(
                block
                for block in blocks
                if block.char_start <= text.index(sentence) < block.char_end
            )
            start = text.index(sentence)
            labels.append(
                {
                    "statement": sentence,
                    "sources": [encode_source(block.block_id, start, start + len(sentence))],
                    "fact_type": "progress",
                    "attributed_to": "user",
                    "subject": f"主题{index}",
                    "predicate": "状态",
                    "object": f"状态{index}",
                }
            )
            truth[sentence] = {
                "statement": sentence,
                "quote": sentence,
                "fact_type": "progress",
                "attributed_to": "user",
                "subject": f"主题{index}",
                "predicate": "状态",
                "object": f"状态{index}",
                "valid_from": None,
                "confidence": 0.9,
            }
        assert ranges

    payload = {
        "eval_set": "eval-fixture",
        "frozen": False,
        "sessions": sessions,
        "labels": labels,
        "contradiction_pairs": [],
    }
    target = tmp_path / "eval.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return target, truth


def _transport(truth: dict[str, dict]) -> object:
    """A stub transport that answers with the labelled facts found in the prompt.

    It scans the user message rather than assuming one fact per block: the splitter merges
    short paragraphs, so a per-block assumption would make the fixture measure the splitter.
    """

    def call(endpoint: str, payload: dict, headers: dict) -> dict:
        user = payload["messages"][-1]["content"]
        found = [fact for sentence, fact in truth.items() if sentence in user]
        body = json.dumps({"facts": found}, ensure_ascii=False)
        return {
            "choices": [{"message": {"content": body}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10},
        }

    return call


def test_the_scorer_produces_a_report_end_to_end(tmp_path: Path, capsys, monkeypatch) -> None:
    """The path that has never run: labels in, extraction, score, report file out."""
    monkeypatch.setenv("AMS_SIDE_LLM_ENDPOINT", "https://side.example/v1")
    monkeypatch.setenv("AMS_SIDE_LLM_MODEL", "stub-model")
    monkeypatch.setenv("AMS_SESSION_LLM_ENDPOINT", "https://session.example/v1")

    eval_set, truth = _fixture(tmp_path)
    reports = tmp_path / "reports"

    code = _module().main(
        [str(eval_set), "--root", str(tmp_path), "--json"],
        transport=_transport(truth),
        reports=reports,
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0, payload
    assert payload["eval_set"] == "eval-fixture"
    assert payload["sessions"] == SESSIONS
    assert payload["precision"] == 1.0
    assert payload["recall"] == 1.0
    assert payload["provenance_coverage"] == 1.0
    assert payload["eval_set_validated"] is True
    assert (reports / f"{payload['extractor_version']}.json").is_file()


def test_the_report_carries_the_versions_that_make_it_comparable(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """§6: a report that does not name its eval set and prompt version is not a report."""
    monkeypatch.setenv("AMS_SIDE_LLM_ENDPOINT", "https://side.example/v1")
    monkeypatch.setenv("AMS_SIDE_LLM_MODEL", "stub-model")
    monkeypatch.setenv("AMS_SESSION_LLM_ENDPOINT", "https://session.example/v1")

    eval_set, truth = _fixture(tmp_path)
    _module().main(
        [str(eval_set), "--root", str(tmp_path), "--json"],
        transport=_transport(truth),
        reports=tmp_path / "reports",
    )
    payload = json.loads(capsys.readouterr().out)

    from ams.extract import EXTRACT_PROMPT_VERSION

    assert payload["eval_set"] == "eval-fixture"
    assert payload["prompt_version"] == EXTRACT_PROMPT_VERSION
    assert payload["model"] == "stub-model"
    assert "failures_by_type" in payload


def test_a_bad_extractor_fails_the_gate(tmp_path: Path, capsys, monkeypatch) -> None:
    """The gate has to be able to fail, or the success path proves nothing."""
    monkeypatch.setenv("AMS_SIDE_LLM_ENDPOINT", "https://side.example/v1")
    monkeypatch.setenv("AMS_SIDE_LLM_MODEL", "stub-model")
    monkeypatch.setenv("AMS_SESSION_LLM_ENDPOINT", "https://session.example/v1")

    eval_set, _ = _fixture(tmp_path)

    def empty(endpoint: str, payload: dict, headers: dict) -> dict:
        return {"choices": [{"message": {"content": '{"facts": []}'}}]}

    code = _module().main(
        [str(eval_set), "--root", str(tmp_path), "--json"],
        transport=empty,
        reports=tmp_path / "reports",
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 1
    assert payload["precision"] == 0.0
    assert payload["recall"] == 0.0
