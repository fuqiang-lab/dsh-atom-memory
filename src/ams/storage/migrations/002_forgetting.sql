-- 002_forgetting.sql：遗忘功能的数据模型（增量改造指令 §2.1、§2.2、§2.3）。
--
-- 约定：
-- * NULL 表示"未设置"——未过期 / 未被取代 / 未遗忘；时间格式同 001，UTC ISO8601 文本，
--   因此可以直接用字符串比较（ADR I5）。
-- * 四种遗忘形态用**列**表达，不用独立表：过期 / 取代只在检索层过滤，软删除才迁移实体链接，
--   三者的可逆性与触发者不同，但都是单条记忆的属性。
-- * SQLite 的 ADD COLUMN 支持 CHECK 与 NOT NULL DEFAULT，约束对新写入生效，
--   老数据按默认值补齐（不回填扫描，兼容"迁移前数据快照仍可读"）。

-- ---------------------------------------------------------------- 记忆：过期 / 取代
ALTER TABLE memories ADD COLUMN expires_at TEXT;
ALTER TABLE memories ADD COLUMN superseded_by TEXT;
ALTER TABLE memories ADD COLUMN superseded_at TEXT;

-- ---------------------------------------------------------------- 记忆：软删除
-- retention_until 在软删除时一次算好：普通遗忘 = forgotten_at + soft_delete_retention_days，
-- 隐私请求 = 遗忘时刻本身（下次清理直接物理删除，跳过保留期）。
ALTER TABLE memories ADD COLUMN forgotten_at TEXT;
ALTER TABLE memories ADD COLUMN forget_reason TEXT
  CHECK (forget_reason IS NULL OR forget_reason IN ('user', 'llm', 'privacy', 'expired'));
ALTER TABLE memories ADD COLUMN retention_until TEXT;

-- ---------------------------------------------------------------- 记忆：来源与访问
-- source 与 attributed_to 正交：attributed_to 记"谁说的"，source 记"这条记忆是怎么进来的"。
-- 取代检测只保护 source='manual'（用户明确表达不被系统悄悄覆盖）。
ALTER TABLE memories ADD COLUMN source TEXT NOT NULL DEFAULT 'auto'
  CHECK (source IN ('manual', 'auto'));

-- 衰减因子只读这两个字段；它们与 hit_count / last_hit_at **无关**
-- （后者是程序性记忆的成功率回写，检索路径不回写，语义不同）。
ALTER TABLE memories ADD COLUMN last_accessed_at TEXT;
ALTER TABLE memories ADD COLUMN access_count INTEGER NOT NULL DEFAULT 0
  CHECK (access_count >= 0);

-- ---------------------------------------------------------------- 实体：已遗忘链接
-- 软删除必须把记忆从"有效链接"迁到"已遗忘链接"，恢复时再迁回；
-- 硬删除才同时清空两者。
ALTER TABLE entities ADD COLUMN forgotten_memory_ids TEXT NOT NULL DEFAULT '[]'
  CHECK (json_valid(forgotten_memory_ids));

-- ---------------------------------------------------------------- 维护任务扫描索引
-- 过期清理：只扫确实设了过期时间的行。
CREATE INDEX IF NOT EXISTS ix_memories_expires
  ON memories (expires_at) WHERE expires_at IS NOT NULL;
-- 软删除保留期清理：只扫已遗忘的行。
CREATE INDEX IF NOT EXISTS ix_memories_retention
  ON memories (retention_until) WHERE forgotten_at IS NOT NULL;
-- 取代链压缩：按被取代者反查。
CREATE INDEX IF NOT EXISTS ix_memories_superseded
  ON memories (superseded_by) WHERE superseded_by IS NOT NULL;
-- 孤实体清理按创建时间切老实体。
CREATE INDEX IF NOT EXISTS ix_entities_created ON entities (created_at);
