"""管理接口：DSH 记忆插件设置页所需的 AMS 侧能力（插件说明书 §13.4–§13.9）。

本模块补齐插件说明书 §13.7 标注为「❌ 需新增」的五个只读/编辑/备份接口：

============================  ==================================================
``list_memories``              浏览：分页 + 类型 / 来源 / 状态 / 时间筛选 + 子串搜索
``update_memory``              编辑：保留 ID 与 source，重算 hash / 向量 / 实体链接
``export_graph``               实体共现图（一跳共现，不是图遍历；§13.5.1 边界）
``export_snapshot``            scope 级完整备份（记忆 / 实体 / 规则 / Skill / 配置）
``import_snapshot``            merge / replace 恢复，replace 必须 ``confirm=True``
============================  ==================================================

两条贯穿全文的约束：

1. **scope 是 filter**（AMS 说明书 §14 第 5 条）：所有查询都走
   ``Scope.memory_filter()`` / ``Scope.entity_filter()``，不在应用层事后筛；
2. **返回给桥接层的一切都是 JSON-safe**：ISO 时间字符串、浮点列表、没有 dataclass /
   enum / bytes。字节流只出现在 ``export_snapshot`` 的返回值上。

与既有门面的分工：本模块只做"插件设置页"这一层的编排，表级的 SQL 仍然留在
``MemoryStore`` / ``EntityStore`` 里（见本次新增的 store 原语）。
"""

from __future__ import annotations

import json
import time
from dataclasses import fields
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from ams.clock import utc_now_iso
from ams.config import Config
from ams.embeddings import embed_one, embed_texts, entity_text, memory_text
from ams.errors import (
    ApprovalRequiredError,
    DuplicateMemoryError,
    InvalidScopeError,
    SchemaValidationError,
)
from ams.memories.extract import MAX_FACT_CHARS
from ams.memories.store import (
    MEMORY_STATUSES,
    MEMORY_TYPES,
    MemoryRecord,
    memory_hash,
)
from ams.scope import Scope
from ams.storage import vec_index
from ams.storage.db import row_field
from ams.storage.vectors import decode
from ams.text.tokenize import lemmatize

if TYPE_CHECKING:  # pragma: no cover - 仅用于类型检查，避免与 service 循环导入
    from ams.service import Ams

SNAPSHOT_SCHEMA_VERSION = "1.0"
# 导入文件大小上限（插件说明书 §13.6.3 安全约束）。
MAX_SNAPSHOT_BYTES = 2 * 1024**3
# 图谱节点硬上限（§13.5.3 性能约束：N 上限 200，不得放大）。
MAX_GRAPH_NODES = 200
# 单个节点携带的 memory_ids 上限：节点点击侧边栏只需要样本，不能把 JSON 撑爆。
MAX_NODE_MEMORY_IDS = 200
# 插件侧的来源词 ↔ AMS 的 source 列（user_manual/auto_extracted 是插件词）。
SOURCE_ALIASES: dict[str, str] = {
    "manual": "manual",
    "user_manual": "manual",
    "auto": "auto",
    "auto_extracted": "auto",
}
# 插件 UI 的“程序性记忆”筛选值写作 procedural，AMS 列值是 procedural_memory；
# 只做输入别名，返回值仍用 AMS 原生枚举（桥接层按自己的标签表展示）。
MEMORY_TYPE_ALIASES: dict[str, str] = {"procedural": "procedural_memory"}
_SENSITIVE_CONFIG_PARTS = (
    "endpoint",
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
)

ProgressCallback = Callable[[dict[str, Any]], None]


class Management:
    """插件设置页接口的实现体；由 ``Ams.management`` 惰性创建。"""

    def __init__(self, ams: "Ams") -> None:
        self.ams = ams
        self.config: Config = ams.config

    # ============================================================ §13.4 浏览

    def list_memories(
        self,
        scope: Scope,
        *,
        page: int = 1,
        page_size: int = 20,
        query: str | None = None,
        memory_type: str | None = None,
        source: str | None = None,
        status: str | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
    ) -> dict[str, Any]:
        """分页浏览 scope 内的记忆（插件说明书 §13.4.1）。

        - ``page`` 1 起；``page_size`` 夹到 1..100，避免一次拉全库；
        - ``query`` 是 data 上的大小写不敏感子串匹配（SQL ``LIKE``），
          与 ``search`` 的向量/BM25 相关性检索**不是**同一件事；
        - ``source`` 接受插件词与 AMS 词（``user_manual`` ↔ ``manual``，
          ``auto_extracted`` ↔ ``auto``）；返回值里的 ``source`` 是 AMS 原生值；
        - ``status`` 由遗忘 / 取代 / 过期三列计算，优先级
          ``forgotten > superseded > expired > normal``；
        - ``created_after`` 含、``created_before`` 不含，直接按 UTC ISO 文本比较。
        """
        _require_scope(scope)
        page = max(1, _coerce_int("page", page, 1))
        page_size = min(100, max(1, _coerce_int("page_size", page_size, 20)))
        source_value = _normalize_source(source)
        if memory_type is not None:
            memory_type = MEMORY_TYPE_ALIASES.get(memory_type, memory_type)
        if memory_type is not None and memory_type not in MEMORY_TYPES:
            raise SchemaValidationError(
                "memory_type 不在枚举内", value=memory_type, allowed=list(MEMORY_TYPES)
            )
        if status is not None and status not in MEMORY_STATUSES:
            raise SchemaValidationError(
                "status 不在枚举内", value=status, allowed=list(MEMORY_STATUSES)
            )

        moment = utc_now_iso()
        records, total = self.ams.memories.browse(
            scope=scope,
            offset=(page - 1) * page_size,
            limit=page_size,
            query=query,
            memory_type=memory_type,
            source=source_value,
            status=status,
            created_after=_optional_text(created_after),
            created_before=_optional_text(created_before),
            now=moment,
        )
        return {
            "items": [_memory_item(record, moment) for record in records],
            "total": int(total),
            "page": page,
            "page_size": page_size,
        }

    # ============================================================ §13.4.3 编辑

    def update_memory(self, memory_id: str, scope: Scope, new_data: str) -> dict[str, Any]:
        """编辑一条记忆（插件说明书 §13.4.3 方案 B）。

        与"删除 + 新增"的区别：ID、source、attributed_to、created_at 全部保留；
        正文 / hash / 分词 / 向量重建，旧实体的链接从两个列表移除后重新抽取并链接。
        新文本与同 scope 内已有记忆重复时抛 ``DuplicateMemoryError``。
        """
        _require_scope(scope)
        memory_id = str(memory_id)
        record = self.ams.memories.get_owned(memory_id, scope)
        if record is None:
            raise SchemaValidationError("记忆不存在", memory_id=memory_id)
        text = _validated_memory_text(new_data)
        data_hash = memory_hash(text)

        duplicate = self.ams.memories.find_by_hash(scope, data_hash)
        if duplicate is not None and duplicate.id != memory_id:
            raise DuplicateMemoryError(
                "编辑后的记忆与同作用域内已有记忆重复",
                memory_id=memory_id,
                duplicate_of=duplicate.id,
            )

        vector = embed_texts(
            self.ams.embeddings,
            [memory_text(text, self.config)],
            self.config.embedding_dim,
            field="memory_vector",
        )[0]
        updated_at = self.ams.memories.update_content(
            memory_id,
            scope=scope,
            text=text,
            text_lemmatized=lemmatize(text),
            data_hash=data_hash,
            vector=vector,
        )

        # 重新抽取实体是旁路 LLM 调用，失败只降级为 skipped，不能让编辑本身失败
        # （§5.1 同款约束：实体链接是旁路，不是写入的前置条件）。
        status = "skipped"
        try:
            status = self.ams.linker.link(memory_id, text, scope).status
        except Exception:  # noqa: BLE001 - 旁路失败按 skipped 上报，不阻塞编辑
            try:
                self.ams.memories.set_entity_link_status(memory_id, "skipped")
            except Exception:  # noqa: BLE001 - 状态回写失败也不改变编辑结果
                pass
        return {
            "memory_id": memory_id,
            "entity_link_status": status,
            "updated_at": updated_at,
        }

    # ============================================================ §13.5 图谱

    def export_graph(
        self,
        scope: Scope,
        *,
        max_nodes: int = 200,
        min_edge_weight: int = 1,
    ) -> dict[str, Any]:
        """导出实体共现图（插件说明书 §13.5.3）。

        这不是知识图谱：只统计"两个实体共同出现在多少条记忆里"，不做多跳遍历，
        也不返回关系谓词（§13.5.1 的边界声明）。

        - 节点按 ``mention_count`` 倒序取前 ``max_nodes`` 个，硬上限 200；
        - 节点携带 ``memory_ids``（本 scope 内仍存活、去重、稳定顺序、每节点最多 200）；
        - 边按节点间 ``memory_ids`` 交集计算，``weight`` = 共同记忆数；
        - 悬空 / 已删除 / 跨作用域的 memory id 一律忽略，不让别人的数据进图。
        """
        _require_scope(scope)
        limit = min(MAX_GRAPH_NODES, max(0, _coerce_int("max_nodes", max_nodes, 200)))
        threshold = max(1, _coerce_int("min_edge_weight", min_edge_weight, 1))

        entities = self.ams.entities.list_scoped(scope)
        total = len(entities)
        selected = sorted(
            entities, key=lambda record: (-record.mention_count, record.id)
        )[:limit]

        live_ids = self.ams.memories.ids_in_scope(scope, live_only=True)
        nodes: list[dict[str, Any]] = []
        full_links: dict[str, list[str]] = {}
        for record in selected:
            links = _dedupe(
                memory_id
                for memory_id in record.linked_memory_ids
                if memory_id in live_ids
            )
            full_links[record.id] = links
            nodes.append(
                {
                    "id": record.id,
                    "canonical_name": record.canonical_name,
                    "entity_type": record.entity_type,
                    "mention_count": int(record.mention_count),
                    "memory_ids": links[:MAX_NODE_MEMORY_IDS],
                }
            )

        edges: list[dict[str, Any]] = []
        for index, source in enumerate(selected):
            source_links = set(full_links[source.id])
            for target in selected[index + 1 :]:
                shared = sorted(source_links.intersection(full_links[target.id]))
                if len(shared) < threshold:
                    continue
                edges.append(
                    {
                        "source_id": source.id,
                        "target_id": target.id,
                        "weight": len(shared),
                        "shared_memory_ids": shared,
                    }
                )
        edges.sort(key=lambda edge: (-edge["weight"], edge["source_id"], edge["target_id"]))
        return {"nodes": nodes, "edges": edges, "truncated": total > len(nodes)}

    # ============================================================ §13.6 导出

    def export_snapshot(self, scope: Scope, *, include_vectors: bool = True) -> bytes:
        """把 scope 内的记忆 / 实体与全局规则 / Skill 打包成 JSON 字节流（§13.6.1）。

        返回 UTF-8 字节；``include_vectors=False`` 时省略 ``vector`` 字段（精简模式）。
        配置快照只保留非敏感项：任何含 endpoint / key / secret / token / password
        的配置名都不导出。

        注意：规则与 Skill 是**文件系统**内容，读取路径为
        ``{agents_home}/rules/*.md`` 与 ``{agents_home}/skills/*/SKILL.md``；
        文件布局不存在的部署导出空列表，不报错。
        """
        _require_scope(scope)
        clause, params = scope.memory_filter()
        memory_rows = self.ams.db.query(
            f"SELECT * FROM memories WHERE {clause} ORDER BY created_at, id", params
        )
        memory_ids = {row["id"] for row in memory_rows}

        memories: list[dict[str, Any]] = []
        for row in memory_rows:
            item: dict[str, Any] = {
                "id": row["id"],
                "payload": _memory_snapshot_payload(row),
            }
            if include_vectors and row["vector"] is not None:
                item["vector"] = _float_list(decode(row["vector"]))
            memories.append(item)

        entity_items: list[dict[str, Any]] = []
        for record in self.ams.entities.list_scoped(scope):
            item = {
                "id": record.id,
                "payload": _entity_snapshot_payload(record, memory_ids),
            }
            if include_vectors:
                vector = self._entity_vector_of(record.id)
                if vector is not None:
                    item["vector"] = vector
            entity_items.append(item)

        snapshot = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "exported_at": utc_now_iso(),
            "scope": scope.as_dict(),
            "embedding_model": self.config.embedding_model,
            "embedding_dim": int(self.config.embedding_dim),
            "memories": memories,
            "entities": entity_items,
            "rules": _read_rules(self.config),
            "skills": _read_skills(self.config),
            "config_snapshot": _config_snapshot(self.config),
        }
        return json.dumps(
            snapshot, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

    def _entity_vector_of(self, entity_id: str) -> list[float] | None:
        row = self.ams.db.query_one("SELECT vector FROM entities WHERE id = ?", (entity_id,))
        if row is None or row["vector"] is None:
            return None
        return _float_list(decode(row["vector"]))

    # ============================================================ §13.6 导入

    def import_snapshot(
        self,
        snapshot_bytes: bytes,
        scope: Scope,
        *,
        mode: str,
        confirm: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """从快照字节流恢复记忆（插件说明书 §13.6.2 / §13.6.3）。

        - ``mode="merge"``：按 data hash 去重后追加；ID 冲突保留现有、跳过导入项；
        - ``mode="replace"``：先物理清空目标 scope 的全部记忆，再全量导入；
          必须在 AMS 层校验 ``confirm=True``，脚本无法绕过 UI 直接清库；
        - 快照 scope 的 ``tenant_id`` / ``user_id`` 必须与目标 scope 一致，
          否则拒绝（防止 A 用户的备份写进 B 用户）；
        - 超过 2 GiB 的 payload 直接拒绝；
        - 主版本必须兼容 ``1.x``。

        **实体链接**：快照带 ``entities`` 时按实体 payload 重建链接（并集合并到已有
        实体上，不覆盖别的作用域链接）；快照没有 ``entities`` 字段时不动记忆的
        ``entity_link_status``——没有实体信息就无法重建，留待后续维护任务处理。

        ``on_progress`` 是可选回调，收到 ``{"phase", "done", "total"}``；回调异常被
        吞掉，避免进度条故障打断一次破坏性导入。返回报告只含 JSON-safe 值。
        """
        start = time.perf_counter()
        _require_scope(scope)
        if mode not in ("merge", "replace"):
            raise SchemaValidationError(
                "mode 只能是 merge 或 replace", value=mode, allowed=["merge", "replace"]
            )
        if not isinstance(snapshot_bytes, (bytes, bytearray)):
            raise SchemaValidationError(
                "snapshot 必须是字节流", got=type(snapshot_bytes).__name__
            )
        if len(snapshot_bytes) > MAX_SNAPSHOT_BYTES:
            raise SchemaValidationError(
                "快照超过 2 GiB 上限", size=len(snapshot_bytes), limit=MAX_SNAPSHOT_BYTES
            )
        if mode == "replace" and confirm is not True:
            raise ApprovalRequiredError(
                "replace 导入必须显式确认", hint="import_snapshot(..., mode='replace', confirm=True)"
            )

        self._notify(on_progress, "validate", 0, 0)
        snapshot = _parse_snapshot(snapshot_bytes)
        _validate_snapshot_scope(snapshot, scope)

        memory_entries = snapshot.get("memories") or []
        if not isinstance(memory_entries, list):
            raise SchemaValidationError("快照 memories 必须是数组")
        entity_entries = snapshot.get("entities")
        if entity_entries is not None and not isinstance(entity_entries, list):
            raise SchemaValidationError("快照 entities 必须是数组")

        total = len(memory_entries)
        store = self.ams.memories
        failed = 0
        skipped_duplicate = 0
        imported = 0

        # ---- 1. 规范化 + hash 去重（先做，避免 replace 清库后才发现快照不可用）----
        candidates: list[tuple[dict[str, Any], Mapping[str, Any]]] = []
        for entry in memory_entries:
            try:
                payload = _snapshot_memory_payload(entry)
            except SchemaValidationError:
                failed += 1
                continue
            candidates.append((payload, entry if isinstance(entry, Mapping) else {}))

        existing_hashes: set[str] = set()
        if mode == "merge" and candidates:
            hashes = [payload["data_hash"] for payload, _ in candidates]
            # 分块查询：导入 10 万条时不要一次塞进 SQLite 的变量上限。
            for start in range(0, len(hashes), 500):
                existing_hashes |= store.existing_hashes(scope, hashes[start : start + 500])

        seen_hashes: set[str] = set()
        prepared: list[tuple[dict[str, Any], list[float]]] = []
        embed_jobs: list[tuple[int, str]] = []
        for payload, entry in candidates:
            data_hash = payload["data_hash"]
            if data_hash in existing_hashes or data_hash in seen_hashes:
                skipped_duplicate += 1
                continue
            seen_hashes.add(data_hash)
            vector = _float_vector(entry.get("vector"), self.config.embedding_dim)
            if vector is None:
                prepared.append((payload, []))
                embed_jobs.append((len(prepared) - 1, payload["data"]))
            else:
                prepared.append((payload, vector))

        if embed_jobs:
            try:
                vectors = embed_texts(
                    self.ams.embeddings,
                    [memory_text(text, self.config) for _, text in embed_jobs],
                    self.config.embedding_dim,
                    field="memory_vector",
                )
            except Exception as exc:  # noqa: BLE001 - 批量重算失败按降级处理
                if mode == "replace":
                    # 破坏性导入前失败：宁可整体拒绝，也不清库后导不进去。
                    raise SchemaValidationError(
                        "导入需要重算向量，但嵌入模型不可用", error=str(exc)
                    ) from exc
                failed += len(embed_jobs)
                drop = {index for index, _ in embed_jobs}
                prepared = [
                    item for index, item in enumerate(prepared) if index not in drop
                ]
            else:
                for (index, _), vector in zip(embed_jobs, vectors):
                    prepared[index] = (prepared[index][0], vector)

        self._notify(on_progress, "prepare", len(prepared), total)

        # ---- 2. 清场 + 批量插入：同一个事务。replace 先删目标 scope，失败整体回滚 ----
        inserted: list[tuple[str, list[float]]] = []
        with self.ams.db.transaction() as conn:
            if mode == "replace":
                self._notify(on_progress, "purge", 0, total)
                store.delete_scope(scope, conn=conn)
            for index, (payload, vector) in enumerate(prepared):
                try:
                    memory_id = store.insert_snapshot(
                        scope=scope, payload=payload, vector=vector, conn=conn
                    )
                except SchemaValidationError:
                    failed += 1
                except Exception:  # noqa: BLE001 - 单行失败不拖垮整批导入
                    failed += 1
                else:
                    if memory_id is None:
                        skipped_duplicate += 1
                    else:
                        imported += 1
                        inserted.append((memory_id, vector))
                if index % 100 == 0:
                    self._notify(on_progress, "memories", index + 1, total)

        if mode == "replace":
            # 清场事务里删掉的记忆 ID 的向量索引条目也要失效：从 BLOB 全量回填最稳。
            try:
                vec_index.rebuild(self.ams.db, self.config)
            except Exception:  # noqa: BLE001 - 索引是派生结构（ADR I2）
                pass
        else:
            for memory_id, vector in inserted:
                try:
                    vec_index.upsert_memory(self.ams.db, memory_id, scope.tenant_id, vector)
                except Exception:  # noqa: BLE001 - 索引是派生结构（ADR I2）
                    pass

        # ---- 4. 实体链接重建（快照带 entities 时才做）----
        if entity_entries is not None:
            self._notify(on_progress, "entities", 0, len(entity_entries))
            live_ids = store.ids_in_scope(scope, live_only=True)
            all_ids = store.ids_in_scope(scope)
            for index, entry in enumerate(entity_entries):
                try:
                    self._import_entity(scope, entry, live_ids, all_ids)
                except Exception:  # noqa: BLE001 - 实体恢复尽力而为，不改变记忆导入结论
                    pass
                if index % 100 == 0:
                    self._notify(on_progress, "entities", index + 1, len(entity_entries))

        # ---- 5. 重建 BM25 索引（§13.6.2 第 6 步）----
        self._rebuild_bm25()
        self._notify(on_progress, "done", total, total)

        duration_ms = int((time.perf_counter() - start) * 1000)
        return {
            "imported": imported,
            "skipped_duplicate": skipped_duplicate,
            "failed": failed,
            "duration_ms": duration_ms,
            "mode": mode,
        }

    # ------------------------------------------------------------ 导入内部

    def _import_entity(
        self,
        scope: Scope,
        entry: Any,
        live_ids: set[str],
        all_ids: set[str],
    ) -> None:
        if not isinstance(entry, Mapping):
            return
        payload = entry.get("payload")
        if not isinstance(payload, Mapping):
            return
        entity_id = str(entry.get("id") or payload.get("id") or "")
        linked = [
            str(memory_id)
            for memory_id in _as_sequence(payload.get("linked_memory_ids"))
            if str(memory_id) in live_ids
        ]
        linked = _dedupe(linked)
        linked_set = set(linked)
        forgotten = [
            str(memory_id)
            for memory_id in _as_sequence(payload.get("forgotten_memory_ids"))
            if str(memory_id) in all_ids and str(memory_id) not in linked_set
        ]
        forgotten = _dedupe(forgotten)

        if entity_id:
            existing = self.ams.entities.get(entity_id)
            if existing is not None:
                if existing.tenant_id != scope.tenant_id:
                    return
                if (
                    self.config.entity_scope_level == "user"
                    and existing.user_scope != scope.entity_user_scope("user")
                ):
                    return
                self.ams.entities.merge_links(
                    existing.id,
                    linked_memory_ids=linked,
                    forgotten_memory_ids=forgotten,
                )
                return

        # ID 不在库里（merge 导入到已有库时很常见）但同名实体已存在：按 name 合并，
        # 否则唯一索引会让这条实体的链接被静默丢掉。
        canonical_name = str(payload.get("canonical_name") or "").strip()
        if canonical_name:
            same_name = self.ams.entities.get_by_name(scope, canonical_name)
            if same_name is not None:
                self.ams.entities.merge_links(
                    same_name.id,
                    linked_memory_ids=linked,
                    forgotten_memory_ids=forgotten,
                )
                return

        vector = self._snapshot_entity_vector(entry, payload)
        restored = dict(payload)
        if entity_id:
            restored["id"] = entity_id
        self.ams.entities.insert_snapshot(
            scope=scope,
            payload=restored,
            vector=vector,
            linked_memory_ids=linked,
            forgotten_memory_ids=forgotten,
        )

    def _snapshot_entity_vector(
        self, entry: Mapping[str, Any], payload: Mapping[str, Any]
    ) -> list[float] | None:
        vector = _float_vector(entry.get("vector"), self.config.embedding_dim)
        if vector is not None:
            return vector
        name = str(payload.get("canonical_name") or "").strip()
        if not name:
            return None
        entity_type = str(payload.get("entity_type") or "other")
        try:
            return embed_one(
                self.ams.embeddings,
                entity_text(name, entity_type, self.config),
                self.config.embedding_dim,
                field="entity_vector",
            )
        except Exception:  # noqa: BLE001 - 实体向量缺失不阻塞导入
            return None

    def _rebuild_bm25(self) -> None:
        bm25 = getattr(self.ams, "bm25", None)
        rebuild = getattr(bm25, "rebuild", None)
        if callable(rebuild):
            try:
                rebuild(self.ams.db)
                return
            except Exception:  # noqa: BLE001 - 重建失败退化为下次查询时全量重建
                pass
        invalidate = getattr(bm25, "invalidate", None)
        if callable(invalidate):
            invalidate()

    @staticmethod
    def _notify(
        callback: ProgressCallback | None, phase: str, done: int, total: int
    ) -> None:
        if callback is None:
            return
        try:
            callback({"phase": phase, "done": int(done), "total": int(total)})
        except Exception:  # noqa: BLE001 - 进度回调不得打断导入
            pass


# ================================================================ 模块级工具


def _require_scope(scope: Any) -> None:
    if not isinstance(scope, Scope):
        raise SchemaValidationError("scope 必须是 Scope 实例", got=type(scope).__name__)


def _coerce_int(name: str, value: Any, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise SchemaValidationError(f"{name} 必须是整数", value=value)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"{name} 必须是整数", value=value) from exc


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_source(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    normalized = SOURCE_ALIASES.get(text)
    if normalized is None:
        raise SchemaValidationError(
            "source 不在枚举内", value=value, allowed=list(SOURCE_ALIASES)
        )
    return normalized


def _validated_memory_text(value: Any) -> str:
    if not isinstance(value, str):
        raise SchemaValidationError("new_data 必须是字符串", got=type(value).__name__)
    text = value.strip()
    if not text:
        raise SchemaValidationError("new_data 不得为空")
    if len(text) > MAX_FACT_CHARS:
        raise SchemaValidationError(
            "new_data 超过单条记忆长度上限", length=len(text), limit=MAX_FACT_CHARS
        )
    return text


def _memory_item(record: MemoryRecord, moment: str) -> dict[str, Any]:
    return {
        "id": record.id,
        "data": record.data,
        "memory_type": record.memory_type,
        "source": record.source,
        "attributed_to": record.attributed_to,
        "created_at": record.created_at,
        "updated_at": record.updated_at or record.created_at,
        "status": _memory_status(record, moment),
        "access_count": int(record.access_count),
        "superseded_by": record.superseded_by,
        "expires_at": record.expires_at,
    }


def _memory_status(record: MemoryRecord, moment: str) -> str:
    """状态计算口径与 ``MemoryStore.browse`` 的 SQL 条件严格一致。"""
    if record.forgotten:
        return "forgotten"
    if record.superseded:
        return "superseded"
    if record.is_expired(moment):
        return "expired"
    return "normal"


def _memory_snapshot_payload(row: Any) -> dict[str, Any]:
    return {
        "memory_type": row["memory_type"],
        "data": row["data"],
        "data_hash": row["data_hash"],
        "text_lemmatized": row["text_lemmatized"],
        "tenant_id": row["tenant_id"],
        "user_id": row["user_id"],
        "agent_id": row["agent_id"],
        "project_id": row["project_id"],
        "attributed_to": row["attributed_to"],
        "lesson_kind": row["lesson_kind"],
        "task_type": row["task_type"],
        "severity": row["severity"],
        "outcome": row["outcome"],
        "tags": _json_list(row["tags_json"]),
        "steps": _json_list(row["steps_json"]),
        "source_memory_ids": _json_list(row["source_memory_ids"]),
        "source_episode_ids": _json_list(row["source_episode_ids"]),
        "entity_link_status": row["entity_link_status"],
        "solidified": bool(row["solidified"]),
        "hit_count": int(row["hit_count"]),
        "success_count": int(row["success_count"]),
        "last_hit_at": row["last_hit_at"],
        "created_at": row["created_at"],
        "expires_at": row_field(row, "expires_at"),
        "superseded_by": row_field(row, "superseded_by"),
        "superseded_at": row_field(row, "superseded_at"),
        "forgotten_at": row_field(row, "forgotten_at"),
        "forget_reason": row_field(row, "forget_reason"),
        "retention_until": row_field(row, "retention_until"),
        "source": row_field(row, "source", "auto") or "auto",
        "last_accessed_at": row_field(row, "last_accessed_at"),
        "access_count": int(row_field(row, "access_count", 0) or 0),
        "updated_at": row_field(row, "updated_at") or row["created_at"],
    }


def _entity_snapshot_payload(record: Any, memory_ids: set[str]) -> dict[str, Any]:
    return {
        "canonical_name": record.canonical_name,
        "entity_type": record.entity_type,
        "tenant_id": record.tenant_id,
        "user_scope": record.user_scope,
        "linked_memory_ids": [
            memory_id for memory_id in record.linked_memory_ids if memory_id in memory_ids
        ],
        "forgotten_memory_ids": [
            memory_id for memory_id in record.forgotten_memory_ids if memory_id in memory_ids
        ],
        "mention_count": int(record.mention_count),
        "truncated": bool(record.truncated),
        "truncated_pending": bool(record.truncated_pending),
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


def _config_snapshot(config: Config) -> dict[str, Any]:
    """配置快照：按字段名剔除敏感项，未来新增的 key/secret 字段自动被挡住。"""
    payload: dict[str, Any] = {}
    for spec in fields(Config):
        lowered = spec.name.lower()
        if any(part in lowered for part in _SENSITIVE_CONFIG_PARTS):
            continue
        payload[spec.name] = getattr(config, spec.name)
    return payload


def _read_rules(config: Config) -> list[dict[str, Any]]:
    root = config.agents_home_path / "rules"
    if not root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.md")):
        content = _read_text(path)
        if content is None:
            continue
        items.append({"path": _relative_path(path, config), "content": content})
    return items


def _read_skills(config: Config) -> list[dict[str, Any]]:
    root = config.agents_home_path / "skills"
    if not root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for directory in sorted(root.iterdir(), key=lambda item: item.name):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        skill_path = directory / "SKILL.md"
        if not skill_path.is_file():
            continue
        content = _read_text(skill_path)
        if content is None:
            continue
        item: dict[str, Any] = {
            "path": _relative_path(skill_path, config),
            "content": content,
        }
        consistency_path = directory / ".consistency.json"
        if consistency_path.is_file():
            raw = _read_text(consistency_path)
            if raw is None:
                item["consistency"] = None
            else:
                try:
                    item["consistency"] = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    item["consistency"] = None
        items.append(item)
    return items


def _read_text(path: Any) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _relative_path(path: Any, config: Config) -> str:
    try:
        return path.relative_to(config.agents_home_path).as_posix()
    except ValueError:
        return str(path)


def _json_list(raw: str | None) -> list[Any]:
    try:
        value = json.loads(raw or "[]")
    except (json.JSONDecodeError, TypeError):
        return []
    return value if isinstance(value, list) else []


def _float_list(values: Sequence[float]) -> list[float]:
    return [float(value) for value in values]


def _float_vector(raw: Any, dim: int) -> list[float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != dim:
        return None
    try:
        return [float(value) for value in raw]
    except (TypeError, ValueError):
        return None


def _as_sequence(value: Any) -> Sequence[Any]:
    return value if isinstance(value, (list, tuple)) else ()


def _dedupe(values: Any) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _parse_snapshot(snapshot_bytes: bytes) -> dict[str, Any]:
    try:
        snapshot = json.loads(bytes(snapshot_bytes).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SchemaValidationError("快照不是合法的 UTF-8 JSON", error=str(exc)) from exc
    if not isinstance(snapshot, dict):
        raise SchemaValidationError("快照顶层必须是 JSON 对象")
    version = snapshot.get("schema_version")
    if not isinstance(version, str) or not version.startswith("1."):
        raise SchemaValidationError(
            "快照 schema 主版本不兼容", schema_version=version, expected="1.x"
        )
    return snapshot


def _validate_snapshot_scope(snapshot: Mapping[str, Any], scope: Scope) -> None:
    snapshot_scope = snapshot.get("scope")
    if not isinstance(snapshot_scope, Mapping):
        raise SchemaValidationError("快照缺少 scope")
    snapshot_tenant = str(snapshot_scope.get("tenant_id") or "")
    if snapshot_tenant != scope.tenant_id or _norm_optional(
        snapshot_scope.get("user_id")
    ) != _norm_optional(scope.user_id):
        raise InvalidScopeError(
            "快照作用域与目标作用域不一致",
            snapshot_scope=dict(snapshot_scope),
            scope=scope.as_dict(),
        )


def _norm_optional(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text or None


def _snapshot_memory_payload(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise SchemaValidationError("快照记忆条目必须是对象")
    payload = entry.get("payload")
    if not isinstance(payload, Mapping):
        raise SchemaValidationError("快照记忆条目缺少 payload")
    payload = dict(payload)
    data = str(payload.get("data") or "").strip()
    if not data:
        raise SchemaValidationError("快照记忆缺少 data")
    payload["data"] = data
    entry_id = entry.get("id")
    if entry_id and not payload.get("id"):
        payload["id"] = str(entry_id)
    # hash / 分词不采信文件：导入时以当前 AMS 的口径重算，避免手工改过的快照绕过去重。
    payload["data_hash"] = memory_hash(data)
    if not str(payload.get("text_lemmatized") or "").strip():
        payload["text_lemmatized"] = lemmatize(data)
    normalized_source = _normalize_source(payload.get("source"))
    payload["source"] = normalized_source or "auto"
    return payload
