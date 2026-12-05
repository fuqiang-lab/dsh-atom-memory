-- 002_forgetting_down.sql：002 的回滚脚本。
--
-- 只用于开发/验收（P1 的"迁移可回滚"），生产回滚以前置备份为准。
-- 顺序要求：先删依赖这些列的索引，再 DROP COLUMN——SQLite 在列仍被索引引用时
-- 会报 "error in index ... after drop column"（实测 3.50.4）。
-- 行内 CHECK 约束随列一起删除，无需单独处理。

DROP INDEX IF EXISTS ix_entities_created;
DROP INDEX IF EXISTS ix_memories_superseded;
DROP INDEX IF EXISTS ix_memories_retention;
DROP INDEX IF EXISTS ix_memories_expires;

ALTER TABLE entities DROP COLUMN forgotten_memory_ids;

ALTER TABLE memories DROP COLUMN access_count;
ALTER TABLE memories DROP COLUMN last_accessed_at;
ALTER TABLE memories DROP COLUMN source;
ALTER TABLE memories DROP COLUMN retention_until;
ALTER TABLE memories DROP COLUMN forget_reason;
ALTER TABLE memories DROP COLUMN forgotten_at;
ALTER TABLE memories DROP COLUMN superseded_at;
ALTER TABLE memories DROP COLUMN superseded_by;
ALTER TABLE memories DROP COLUMN expires_at;
