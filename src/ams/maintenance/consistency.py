"""§6.5 一致性校验。

校验项（说明书表格）：

| 校验项              | 方法                          | 不一致时动作             |
| :------------------ | :---------------------------- | :----------------------- |
| 源记忆存在性        | 按 source_memory_ids 查 memories | 全失效→废弃；部分失效→告警 |
| 步骤一致性          | 旁路 LLM 对比步骤与源记忆      | 生成更新草稿（本模块只标记 needs_update，草稿由 §6.3 负责） |
| frontmatter 完整性  | schema 校验                   | 报告                   |
| 目录与 name 一致性  | 字符串比对                     | 告警，不自动修正         |
| 项目级/全局同名冲突 | 扫两个目录                     | 告警，项目级优先         |

两条成本控制：
1. **先哈希短路**：内容与源记忆都没变就完全不调 LLM（§6.5 最后一条）；
2. 哈希与检查时间存在旁挂文件 ``{skill}/.consistency.json``，不混进 frontmatter
   （组 E 裁决 E2：frontmatter 会被发现机制解析展示）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ams import frontmatter
from ams.clock import utc_now_iso
from ams.config import Config
from ams.errors import SchemaValidationError
from ams.llm.provider import SideLLM, call_side_llm, parse_json_payload
from ams.skills.model import SkillFields, render_body
from ams.skills.paths import atomic_write, skills_root
from ams.skills.render import parse_skill
from ams.storage.db import Database

CONSISTENCY_FILE = ".consistency.json"
SCHEMA_VERSION = "1.0"

ISSUE_FRONTMATTER = "frontmatter_invalid"
ISSUE_NAME_MISMATCH = "name_dir_mismatch"
ISSUE_SOURCE_ALL_MISSING = "source_all_missing"
ISSUE_SOURCE_PARTIAL_MISSING = "source_partial_missing"
ISSUE_STEPS_DRIFT = "steps_drift"
ISSUE_NAME_CONFLICT = "project_global_name_conflict"

ACTION_DEPRECATE = "deprecated"
ACTION_NEEDS_UPDATE = "needs_update"

STEPS_COMPARE_SYSTEM = """你是记忆系统的一致性校验器。只输出 JSON。

给定一份 Skill 的步骤，以及它的源记忆（程序性记忆）内容，判断 Skill 步骤是否已经与源记忆漂移。
漂移指：源记忆里的动作/命令/顺序与 Skill 步骤不一致。

输出格式（严格）：
{"drift": true, "reasons": ["源记忆改为使用 kustomize，Skill 仍是 kubectl apply -f"]}

一致时：{"drift": false, "reasons": []}"""


@dataclass(frozen=True, slots=True)
class ConsistencyReport:
    skill_name: str
    scope_level: str
    path: str
    issues: tuple[str, ...] = ()
    action: str | None = None
    detail: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues


class ConsistencyChecker:
    def __init__(
        self,
        db: Database,
        config: Config,
        side_llm: SideLLM | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.side_llm = side_llm

    # ------------------------------------------------------------ 单文件

    def check_skill(
        self,
        path: Path,
        scope_level: str,
        *,
        project_root: str | Path | None = None,
        compare_steps: bool = True,
    ) -> ConsistencyReport:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            return ConsistencyReport(
                skill_name=path.parent.name,
                scope_level=scope_level,
                path=str(path),
                issues=(ISSUE_FRONTMATTER,),
                detail=(str(exc),),
            )

        try:
            document = parse_skill(text, path=path)
        except (SchemaValidationError, frontmatter.FrontmatterError) as exc:
            return ConsistencyReport(
                skill_name=path.parent.name,
                scope_level=scope_level,
                path=str(path),
                issues=(ISSUE_FRONTMATTER,),
                detail=(str(exc),),
            )

        issues: list[str] = []
        details: list[str] = []
        action: str | None = None

        if path.parent.name != document.fields.name:
            issues.append(ISSUE_NAME_MISMATCH)
            details.append(f"目录 {path.parent.name} 与 name {document.fields.name} 不一致")

        sources = document.fields.source_memory_ids
        existing, missing = self._split_sources(sources)
        if missing and not existing:
            issues.append(ISSUE_SOURCE_ALL_MISSING)
            details.append(f"源记忆全部失效：{', '.join(missing)}")
            action = ACTION_DEPRECATE
        elif missing:
            issues.append(ISSUE_SOURCE_PARTIAL_MISSING)
            details.append(f"源记忆部分失效：{', '.join(missing)}")

        content_hash = sha256_text(text)
        source_hash = self._source_hash(existing)
        meta = self._read_meta(path.parent)
        unchanged = (
            meta.get("skill_content_hash") == content_hash
            and meta.get("source_hash") == source_hash
        )

        if compare_steps and self.side_llm is not None and not unchanged and existing:
            drift, reasons = self._compare_steps(document, existing)
            if drift:
                issues.append(ISSUE_STEPS_DRIFT)
                details.extend(reasons)
                action = action or ACTION_NEEDS_UPDATE

        self._write_meta(path.parent, content_hash, source_hash)
        if action == ACTION_DEPRECATE:
            self._deprecate(path, document)

        return ConsistencyReport(
            skill_name=document.fields.name,
            scope_level=scope_level,
            path=str(path),
            issues=tuple(issues),
            action=action,
            detail=tuple(details),
        )

    # ------------------------------------------------------------ 全量

    def check_all(self, project_root: str | Path | None = None) -> list[ConsistencyReport]:
        reports: list[ConsistencyReport] = []
        global_names: set[str] = set()

        for path in self._skill_files(skills_root(self.config)):
            report = self.check_skill(path, "global")
            reports.append(report)
            global_names.add(path.parent.name)

        if project_root is not None:
            for path in self._skill_files(project_root_path(project_root)):
                report = self.check_skill(path, "project", project_root=project_root)
                if path.parent.name in global_names:
                    report = replace(
                        report,
                        issues=(*report.issues, ISSUE_NAME_CONFLICT),
                        detail=(*report.detail, "项目级与全局存在同名 Skill，注入/加载按项目级优先"),
                    )
                reports.append(report)
        return reports

    # ------------------------------------------------------------ 内部

    @staticmethod
    def _skill_files(root: Path) -> Iterable[Path]:
        if not root.is_dir():
            return []
        return sorted(
            directory / "SKILL.md"
            for directory in root.iterdir()
            if directory.is_dir() and not directory.name.startswith(".") and (directory / "SKILL.md").is_file()
        )

    def _split_sources(self, sources: Sequence[str]) -> tuple[list[str], list[str]]:
        if not sources:
            return [], []
        placeholders = ", ".join("?" for _ in sources)
        rows = self.db.query(
            f"SELECT id FROM memories WHERE id IN ({placeholders})", tuple(sources)
        )
        existing = {row["id"] for row in rows}
        return (
            [source for source in sources if source in existing],
            [source for source in sources if source not in existing],
        )

    def _source_hash(self, existing: Sequence[str]) -> str:
        if not existing:
            return ""
        placeholders = ", ".join("?" for _ in existing)
        rows = self.db.query(
            f"SELECT id, data, data_hash FROM memories WHERE id IN ({placeholders}) ORDER BY id",
            tuple(existing),
        )
        digest = hashlib.sha256()
        for row in rows:
            digest.update(f"{row['id']}:{row['data_hash']}:{row['data']}".encode("utf-8"))
        return digest.hexdigest()

    def _compare_steps(self, document: Any, existing: Sequence[str]) -> tuple[bool, list[str]]:
        placeholders = ", ".join("?" for _ in existing)
        rows = self.db.query(
            f"SELECT id, data, steps_json FROM memories WHERE id IN ({placeholders}) ORDER BY id",
            tuple(existing),
        )
        lines = ["Skill 步骤："]
        for index, step in enumerate(document.body.steps, start=1):
            lines.append(f"{index}. {step}")
        lines.append("源记忆：")
        for row in rows:
            lines.append(f"- {row['data']}")
            steps = json.loads(row["steps_json"] or "[]")
            for step in steps:
                action = step.get("action") if isinstance(step, Mapping) else step
                lines.append(f"  · {action}")

        try:
            payload = call_side_llm(
                self.side_llm,
                system=STEPS_COMPARE_SYSTEM,
                user="\n".join(lines),
                timeout_ms=self.config.side_llm_timeout_ms,
                purpose="步骤一致性对比",
            )
        except Exception:  # 维护侧失败不阻塞，下个周期再比
            return False, []
        if isinstance(payload, str):
            try:
                payload = parse_json_payload(payload, purpose="步骤一致性对比")
            except SchemaValidationError:
                return False, []
        if not isinstance(payload, Mapping):
            return False, []
        reasons = [str(item) for item in (payload.get("reasons") or ())]
        return bool(payload.get("drift")), reasons

    @staticmethod
    def _read_meta(directory: Path) -> dict[str, Any]:
        path = directory / CONSISTENCY_FILE
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _write_meta(directory: Path, content_hash: str, source_hash: str) -> None:
        payload = {
            "source_hash": source_hash,
            "skill_content_hash": content_hash,
            "last_checked_at": utc_now_iso(),
            "schema_version": SCHEMA_VERSION,
        }
        atomic_write(directory / CONSISTENCY_FILE, json.dumps(payload, indent=2) + "\n")

    def _deprecate(self, path: Path, document: Any) -> None:
        """源记忆全部失效 → 标记 deprecated，文件保留、不删（§6.4）。"""
        if document.fields.status == "deprecated":
            return
        fields: SkillFields = replace(document.fields, status="deprecated")
        body = render_body(document.body.steps, document.body.notes)
        atomic_write(path, frontmatter.render(fields.to_mapping(), body))


def project_root_path(project_root: str | Path) -> Path:
    """``{project}/.agents/skills``。"""
    from ams.skills.paths import project_skills_root

    return project_skills_root(project_root)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
