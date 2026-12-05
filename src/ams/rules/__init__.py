"""项目级经验教训文件（说明书 §4.3）。

路径：``{project}/.agents/rules/{rule_id}.md``，Markdown + YAML frontmatter。
本模块只负责解析与校验，不做匹配（匹配在 ``ams.retrieval.rule_path``）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ams.rules.frontmatter import FrontmatterError, parse

REQUIRED_FIELDS = ("rule_id", "task_type", "severity")
SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1}


@dataclass(frozen=True, slots=True)
class RuleEntry:
    rule_id: str
    task_type: str
    severity: str
    tags: tuple[str, ...]
    source_memory_ids: tuple[str, ...]
    body: str
    path: Path
    # §6.5：目录与 rule_id 不一致只告警，不自动修正
    id_matches_filename: bool = True

    @property
    def severity_rank(self) -> int:
        return SEVERITY_RANK.get(self.severity, 0)


class RuleLoadError(ValueError):
    """规则文件缺失必填字段或类型不符。"""


def parse_rule(path: Path) -> RuleEntry:
    raw = path.read_text(encoding="utf-8")
    try:
        data, body = parse(raw)
    except FrontmatterError as exc:
        raise RuleLoadError(f"{path.name}: {exc}") from exc

    missing = [name for name in REQUIRED_FIELDS if not data.get(name)]
    if missing:
        raise RuleLoadError(f"{path.name}: frontmatter 缺必填字段 {missing}")

    severity = str(data["severity"]).strip().lower()
    if severity not in SEVERITY_RANK:
        raise RuleLoadError(f"{path.name}: severity 必须是 low/medium/high，收到 {severity!r}")

    rule_id = str(data["rule_id"]).strip()
    return RuleEntry(
        rule_id=rule_id,
        task_type=str(data["task_type"]).strip(),
        severity=severity,
        tags=tuple(str(tag) for tag in (data.get("tags") or ())),
        source_memory_ids=tuple(str(item) for item in (data.get("source_memory_ids") or ())),
        body=body,
        path=path,
        id_matches_filename=rule_id == path.stem,
    )


@dataclass(frozen=True, slots=True)
class RuleLoadResult:
    entries: tuple[RuleEntry, ...]
    errors: tuple[str, ...]

    def __iter__(self):
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)


def load_rules(rules_dir: Path | None) -> RuleLoadResult:
    """扫描目录；单文件损坏只记录错误，不影响其它规则（发现机制由 Agent 运行时负责）。"""
    if rules_dir is None or not rules_dir.is_dir():
        return RuleLoadResult(entries=(), errors=())
    entries: list[RuleEntry] = []
    errors: list[str] = []
    for path in sorted(rules_dir.glob("*.md")):
        try:
            entries.append(parse_rule(path))
        except (RuleLoadError, OSError) as exc:
            errors.append(str(exc))
    return RuleLoadResult(entries=tuple(entries), errors=tuple(errors))


def rules_dir_for(project_root: str | Path) -> Path:
    return Path(project_root) / ".agents" / "rules"


def as_dict(entry: RuleEntry) -> dict[str, Any]:
    return {
        "rule_id": entry.rule_id,
        "task_type": entry.task_type,
        "severity": entry.severity,
        "tags": list(entry.tags),
        "source_memory_ids": list(entry.source_memory_ids),
        "path": str(entry.path),
    }
