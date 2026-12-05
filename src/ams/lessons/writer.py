"""经验教训写入：双轨分流（说明书 §5.2、§4.3、§10.1）。

    任务上下文 ──▶ 旁路 LLM 生成结构化教训（四要素 + metadata）
                ──▶ 作用域判定（§5.2 步骤 2）
                     ├─ 项目级 → {project}/.agents/rules/{rule_id}.md
                     └─ 全局   → memories(memory_type=lesson, project_id=null)
                                 + 按 §5.1 步骤 5–7 抽取并链接实体

作用域判定优先级：LLM 给出的 ``reuse_scope`` > 文本是否含项目特有标识。
标识来源只取**可验证的两个**：``scope.project_id`` 与项目目录名（ADR I13），
不猜仓库名——猜错会把该留在项目里的教训写进全局库。
"""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ams.clock import utc_now_iso
from ams.config import Config
from ams.embeddings import EmbeddingProvider, embed_one, memory_text
from ams.entities.linker import EntityLinker
from ams.errors import LLMUnavailableError, SchemaValidationError
from ams.lessons.context import TaskContext
from ams.lessons.extract import LessonDraft, extract_lesson
from ams.llm.provider import SideLLM
from ams.memories.store import MemoryStore, memory_hash
from ams.rules import rules_dir_for
from ams.rules.frontmatter import FrontmatterError, parse as parse_frontmatter
from ams.scope import Scope
from ams.storage.db import Database
from ams.text.tokenize import lemmatize

ScopeLevel = Literal["project", "global"]

_SLUG_KEEP = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True, slots=True)
class LessonWriteResult:
    """§10.1 的返回：``{path | memory_id, scope_level}``。"""

    scope_level: ScopeLevel
    path: Path | None = None
    memory_id: str | None = None
    rule_id: str | None = None
    entity_status: str | None = None
    duplicate: bool = False


class LessonWriter:
    def __init__(
        self,
        db: Database,
        config: Config,
        side_llm: SideLLM,
        embeddings: EmbeddingProvider,
        linker: EntityLinker | None = None,
        store: MemoryStore | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.side_llm = side_llm
        self.embeddings = embeddings
        self.store = store or MemoryStore(db, config)
        self.linker = linker or EntityLinker(db, config, side_llm, embeddings)

    # ------------------------------------------------------------ §10.1

    def add_lesson(
        self,
        task_context: TaskContext,
        scope: Scope,
        project_root: str | Path | None = None,
        *,
        source: str = "auto",
    ) -> LessonWriteResult:
        draft = extract_lesson(self.side_llm, task_context, self.config)
        level = decide_scope(draft, scope, project_root)
        if level == "project":
            return self._write_project(draft, scope, project_root)
        return self._write_global(draft, scope, source)

    # ------------------------------------------------------------ 项目级

    def _write_project(
        self, draft: LessonDraft, scope: Scope, project_root: str | Path | None
    ) -> LessonWriteResult:
        if project_root is None:
            raise SchemaValidationError(
                "教训判定为项目级，但未提供 project_root（无法定位 .agents/rules）",
                rule_id=draft.rule_id,
            )
        directory = rules_dir_for(project_root)
        directory.mkdir(parents=True, exist_ok=True)
        rule_id = draft.rule_id or slugify(draft.title, draft.task_type)
        path = directory / f"{rule_id}.md"

        created_at, sources = _existing_metadata(path)
        content = render_rule_file(
            draft, rule_id=rule_id, created_at=created_at, source_memory_ids=sources
        )
        _atomic_write(path, content)
        return LessonWriteResult(
            scope_level="project", path=path, rule_id=rule_id
        )

    # ------------------------------------------------------------ 全局

    def _write_global(self, draft: LessonDraft, scope: Scope, source: str = "auto") -> LessonWriteResult:
        global_scope = Scope(
            tenant_id=scope.tenant_id, user_id=scope.user_id, agent_id=scope.agent_id
        )
        text = draft.to_memory_text()
        data_hash = memory_hash(text)

        existing = self.store.find_by_hash(global_scope, data_hash)
        if existing is not None:
            return LessonWriteResult(
                scope_level="global", memory_id=existing.id, duplicate=True
            )

        vector = embed_one(
            self.embeddings,
            memory_text(text, self.config),
            self.config.embedding_dim,
            field="lesson_vector",
        )
        memory_id = self.store.insert_lesson(
            scope=global_scope,
            text=text,
            text_lemmatized=lemmatize(text),
            data_hash=data_hash,
            vector=vector,
            lesson_kind=draft.lesson_kind,
            task_type=draft.task_type,
            severity=draft.severity,
            outcome=draft.outcome,
            tags=draft.tags,
            source=source,
        )
        if memory_id is None:  # 并发写入抢先落库
            again = self.store.find_by_hash(global_scope, data_hash)
            return LessonWriteResult(
                scope_level="global",
                memory_id=again.id if again else None,
                duplicate=True,
            )

        status = self._link(memory_id, text, global_scope)
        return LessonWriteResult(scope_level="global", memory_id=memory_id, entity_status=status)

    def _link(self, memory_id: str, text: str, scope: Scope) -> str:
        """§5.2 步骤 2b：全局教训按 §5.1 步骤 5–7 做实体链接，失败降级不阻塞。"""
        try:
            return self.linker.link(memory_id, text, scope).status
        except (LLMUnavailableError, SchemaValidationError):
            self.store.set_entity_link_status(memory_id, "skipped")
            return "skipped"


# ------------------------------------------------------------------ 作用域判定

def decide_scope(
    draft: LessonDraft, scope: Scope, project_root: str | Path | None
) -> ScopeLevel:
    if draft.reuse_scope == "project":
        return "project"
    if draft.reuse_scope == "global":
        return "global"
    identities = project_identities(scope, project_root)
    if identities and any(token in _draft_text(draft) for token in identities):
        return "project"
    return "global"


def project_identities(scope: Scope, project_root: str | Path | None) -> set[str]:
    """可验证的项目标识：project_id 与项目目录名（长度 ≥3 才算，避免误判）。"""
    candidates = {scope.project_id or ""}
    if project_root is not None:
        candidates.add(Path(project_root).name)
    return {token for token in candidates if len(token) >= 3}


def _draft_text(draft: LessonDraft) -> str:
    return " ".join(
        [draft.title, draft.action, draft.result, draft.reason, draft.improvement]
    )


# ------------------------------------------------------------------ 文件写入

def slugify(title: str, task_type: str) -> str:
    """生成文件系统安全的 rule_id；无法转写时退回 task_type + 标题哈希。"""
    base = _SLUG_KEEP.sub("-", title.lower()).strip("-")
    if len(base) < 3:
        base = _SLUG_KEEP.sub("-", task_type.lower()).strip("-")
    if len(base) < 3:
        base = "rule"
    return f"{base[:48]}-{hashlib.sha1(title.encode('utf-8')).hexdigest()[:6]}"


def render_rule_file(
    draft: LessonDraft,
    *,
    rule_id: str,
    created_at: str,
    source_memory_ids: tuple[str, ...] = (),
) -> str:
    """§4.3 的规则文件格式：frontmatter + 四要素正文。"""
    tags = ", ".join(draft.tags)
    sources = ", ".join(source_memory_ids)
    return (
        "---\n"
        f"rule_id: {rule_id}\n"
        f"task_type: {draft.task_type}\n"
        f"severity: {draft.severity}\n"
        f"tags: [{tags}]\n"
        f"created_at: {created_at}\n"
        f"source_memory_ids: [{sources}]\n"
        "---\n\n"
        f"{draft.body()}"
    )


def _existing_metadata(path: Path) -> tuple[str, tuple[str, ...]]:
    """同 rule_id 已存在时沿用 created_at 与溯源 ID（不覆盖历史溯源）。"""
    if not path.is_file():
        return utc_now_iso()[:10], ()
    try:
        data, _ = parse_frontmatter(path.read_text(encoding="utf-8"))
    except (FrontmatterError, OSError):
        return utc_now_iso()[:10], ()
    created_at = str(data.get("created_at") or utc_now_iso()[:10])
    sources = tuple(str(item) for item in (data.get("source_memory_ids") or ()))
    return created_at, sources


def _atomic_write(path: Path, content: str) -> None:
    """临时文件 + rename 原子替换（§11 #14：Agent 可能正在读该文件）。"""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
