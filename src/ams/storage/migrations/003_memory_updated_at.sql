-- 003_memory_updated_at.sql：记忆的"最后更新时间"（DSH 插件说明书 §13.4.3、§13.6）。
--
-- 记忆原先只有 created_at（§4.1 字段表），而插件列表与编辑接口要求
-- `updated_at`：编辑后必须能看出这条记忆在什么时候被改过。
-- 本迁移只做两件事：加列 + 用 created_at 回填历史行。
-- 未编辑过的记忆 updated_at 保持 NULL（或回填值），读取侧回退到 created_at；
-- 既有写入路径不写这一列，因此不改变任何已有行为。
ALTER TABLE memories ADD COLUMN updated_at TEXT;

UPDATE memories SET updated_at = created_at WHERE updated_at IS NULL;
