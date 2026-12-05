"""项目规则路测试（§4.3、§7.1.2、§8.2）。"""

from __future__ import annotations

import pytest

from ams.config import Config
from ams.retrieval import rule_path
from ams.rules import load_rules, rules_dir_for

RULE_TEMPLATE = """---
rule_id: {rule_id}
task_type: {task_type}
severity: {severity}
tags: [{tags}]
source_memory_ids: [mem_02, mem_03]
created_at: 2026-12-05
---

# 教训：{rule_id}

- **当时做了什么**：先检查日志
- **下次应该改变**：先看最近部署
"""


def make_config(**overrides) -> Config:
    base = dict(
        db_path=":memory:",
        embedding_dim=4,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
    )
    base.update(overrides)
    return Config(**base)


def write_rule(root, rule_id, task_type="incident_response", severity="high", tags="deployment, troubleshooting", body_chars=0):
    directory = rules_dir_for(root)
    directory.mkdir(parents=True, exist_ok=True)
    text = RULE_TEMPLATE.format(rule_id=rule_id, task_type=task_type, severity=severity, tags=tags)
    if body_chars:
        text += "\n" + "补" * body_chars
    (directory / f"{rule_id}.md").write_text(text, encoding="utf-8")
    return directory / f"{rule_id}.md"


@pytest.fixture()
def project(tmp_path):
    return tmp_path / "proj_a"


def test_rules_parse_frontmatter_and_body(project):
    write_rule(project, "incident-response")

    result = load_rules(rules_dir_for(project))

    assert result.errors == ()
    entry = result.entries[0]
    assert entry.rule_id == "incident-response"
    assert entry.task_type == "incident_response"
    assert entry.severity == "high"
    assert entry.tags == ("deployment", "troubleshooting")
    assert entry.source_memory_ids == ("mem_02", "mem_03")
    assert "先看最近部署" in entry.body
    assert entry.id_matches_filename is True


def test_missing_directory_yields_empty(project):
    assert len(load_rules(rules_dir_for(project))) == 0
    assert len(load_rules(None)) == 0


def test_broken_frontmatter_is_reported_not_raised(project):
    directory = rules_dir_for(project)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "broken.md").write_text("没有 frontmatter 的文件", encoding="utf-8")
    (directory / "missing.md").write_text("---\nrule_id: x\n---\nbody", encoding="utf-8")
    write_rule(project, "good-rule")

    result = load_rules(directory)

    assert len(result.entries) == 1
    assert len(result.errors) == 2


def test_task_type_match_outranks_tag_match(project):
    write_rule(project, "type-hit", task_type="incident_response", tags="other")
    write_rule(project, "tag-hit", task_type="feature_dev", tags="deployment")
    config = make_config()

    path, errors = rule_path.search(config, project, "incident_response", ["deployment"])

    assert errors == ()
    assert path.ids[0] == "type-hit"
    assert path.scores["type-hit"] == pytest.approx(1.0)
    assert path.scores["tag-hit"] == pytest.approx(0.5)


def test_no_match_returns_empty(project):
    write_rule(project, "unrelated", task_type="feature_dev", tags="ui")
    path, _ = rule_path.search(make_config(), project, "incident_response", ["deployment"])
    assert path.ids == ()


def test_severity_breaks_ties(project):
    write_rule(project, "a-low", severity="low", tags="deployment")
    write_rule(project, "b-high", severity="high", tags="deployment")
    path, _ = rule_path.search(make_config(), project, None, ["deployment"])
    assert path.ids == ("b-high", "a-low")


def test_rule_count_is_capped_by_config(project):
    for index in range(5):
        write_rule(project, f"rule-{index}", tags="deployment")
    config = make_config(top_n_rule=3, rule_injection_cap=20)

    path, _ = rule_path.search(config, project, None, ["deployment"])

    assert len(path.ids) == 3


def test_none_project_root_returns_empty():
    path, errors = rule_path.search(make_config(), None, "incident_response", ["x"])
    assert path.ids == ()
    assert errors == ()
