-- 001_init.sql：说明书 §4 数据模型的落地（ADR-0001）。
-- 约定：scope 分量缺省存空串（NULL 会让唯一去重索引失效）；时间统一 UTC ISO8601 文本。

CREATE TABLE IF NOT EXISTS schema_meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

-- ---------------------------------------------------------------- 向量主集合：memories
CREATE TABLE IF NOT EXISTS memories (
  id                 TEXT PRIMARY KEY,
  memory_type        TEXT NOT NULL CHECK (memory_type IN ('atomic_fact', 'lesson', 'procedural_memory')),
  data               TEXT NOT NULL,
  data_hash          TEXT NOT NULL,
  text_lemmatized    TEXT NOT NULL,
  tenant_id          TEXT NOT NULL,
  user_id            TEXT NOT NULL DEFAULT '',
  agent_id           TEXT NOT NULL DEFAULT '',
  project_id         TEXT NOT NULL DEFAULT '',
  attributed_to      TEXT NOT NULL CHECK (attributed_to IN ('user', 'agent', 'system', 'external')),
  lesson_kind        TEXT CHECK (lesson_kind IS NULL OR lesson_kind IN ('best_practice', 'pitfall', 'anti_pattern')),
  task_type          TEXT,
  severity           TEXT CHECK (severity IS NULL OR severity IN ('low', 'medium', 'high')),
  outcome            TEXT CHECK (outcome IS NULL OR outcome IN ('success', 'failure', 'partial')),
  tags_json          TEXT NOT NULL DEFAULT '[]',
  steps_json         TEXT CHECK (steps_json IS NULL OR json_valid(steps_json)),
  source_memory_ids  TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(source_memory_ids)),
  source_episode_ids TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(source_episode_ids)),
  entity_link_status TEXT NOT NULL DEFAULT 'pending' CHECK (entity_link_status IN ('linked', 'skipped', 'pending')),
  solidified         INTEGER NOT NULL DEFAULT 0 CHECK (solidified IN (0, 1)),
  hit_count          INTEGER NOT NULL DEFAULT 0 CHECK (hit_count >= 0),
  success_count      INTEGER NOT NULL DEFAULT 0 CHECK (success_count >= 0),
  last_hit_at        TEXT,
  vector             BLOB,
  created_at         TEXT NOT NULL
);

-- 写入去重（§5.1 步骤 3）：按完整 scope + 文本 hash。
CREATE UNIQUE INDEX IF NOT EXISTS ux_memories_scope_hash
  ON memories (tenant_id, user_id, agent_id, project_id, data_hash);
-- 检索路径的 scope 过滤 + memory_type 过滤（§7.1 语义路 / BM25 路）。
CREATE INDEX IF NOT EXISTS ix_memories_scope_type
  ON memories (tenant_id, user_id, agent_id, project_id, memory_type);
-- 固化候选扫描（§5.3）。
CREATE INDEX IF NOT EXISTS ix_memories_solidify_candidates
  ON memories (memory_type, solidified);
-- 实体链接补挂（entity_link_status=skipped / pending 的重试扫描）。
CREATE INDEX IF NOT EXISTS ix_memories_link_status
  ON memories (entity_link_status);

-- ---------------------------------------------------------------- 实体集合：entities
CREATE TABLE IF NOT EXISTS entities (
  id                TEXT PRIMARY KEY,
  canonical_name    TEXT NOT NULL,
  entity_type       TEXT NOT NULL CHECK (entity_type IN ('person', 'org', 'product', 'tool', 'project', 'place', 'event', 'other')),
  tenant_id         TEXT NOT NULL,
  user_scope        TEXT NOT NULL DEFAULT '',
  linked_memory_ids TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(linked_memory_ids)),
  mention_count     INTEGER NOT NULL DEFAULT 0 CHECK (mention_count >= 0),
  truncated         INTEGER NOT NULL DEFAULT 0 CHECK (truncated IN (0, 1)),
  truncated_pending INTEGER NOT NULL DEFAULT 0 CHECK (truncated_pending IN (0, 1)),
  vector            BLOB,
  created_at        TEXT NOT NULL,
  updated_at        TEXT NOT NULL
);

-- 同一 scope 内同名实体不得重复创建（并发写入下的兜底）；跨 scope 允许同名。
CREATE UNIQUE INDEX IF NOT EXISTS ux_entities_scope_name
  ON entities (tenant_id, user_scope, canonical_name);
-- 容量上限淘汰的异步扫描（§4.5.4）。
CREATE INDEX IF NOT EXISTS ix_entities_truncate_pending
  ON entities (truncated_pending) WHERE truncated_pending = 1;

-- ---------------------------------------------------------------- 异步写入队列（§10.1、组 A 裁决 A2）
-- 待办队列不等于审计历史：任务完成即物理删除。
CREATE TABLE IF NOT EXISTS task_queue (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  task_type  TEXT NOT NULL,
  payload    TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(payload)),
  status     TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running')),
  attempts   INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  run_after  TEXT,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_task_queue_pickup ON task_queue (status, run_after, id);

-- ---------------------------------------------------------------- 审批（§5.3、§6.1、组 E 裁决 E1）
-- 权威数据是 .pending/{name}/request.json；此表是启动时重建的索引，不是审计层。
CREATE TABLE IF NOT EXISTS approvals (
  approval_id       TEXT PRIMARY KEY,
  skill_name        TEXT NOT NULL,
  scope_level       TEXT NOT NULL CHECK (scope_level IN ('global', 'project')),
  draft_path        TEXT NOT NULL,
  source_memory_ids TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(source_memory_ids)),
  trigger_reason    TEXT,
  summary           TEXT,
  status            TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected', 'timeout')),
  created_at        TEXT NOT NULL,
  expires_at        TEXT NOT NULL,
  rejection_reason  TEXT,
  updated_at        TEXT NOT NULL
);

-- 同 name 的 pending 草稿唯一：审批期间的重复固化必须复用草稿（§5.3、§6.7、§11 #11）。
CREATE UNIQUE INDEX IF NOT EXISTS ux_approvals_pending_skill
  ON approvals (skill_name, scope_level) WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS ix_approvals_status ON approvals (status, expires_at);

-- ---------------------------------------------------------------- Skill 状态索引（§4.4、§6）
-- 权威数据是 SKILL.md 文件与其旁挂 .consistency.json；此表供扫描与一致性校验做索引。
CREATE TABLE IF NOT EXISTS skills (
  skill_name      TEXT NOT NULL,
  scope_level     TEXT NOT NULL CHECK (scope_level IN ('global', 'project')),
  project_id      TEXT NOT NULL DEFAULT '',
  version         TEXT NOT NULL,
  status          TEXT NOT NULL CHECK (status IN ('draft', 'pending_approval', 'active', 'deprecated')),
  skill_path      TEXT NOT NULL,
  content_hash    TEXT NOT NULL,
  source_hash     TEXT NOT NULL DEFAULT '',
  last_checked_at TEXT,
  approved_by     TEXT,
  updated_at      TEXT NOT NULL,
  PRIMARY KEY (skill_name, scope_level, project_id)
);

CREATE INDEX IF NOT EXISTS ix_skills_status ON skills (status);
