-- 003_memory_updated_at_down.sql：003 的回滚脚本。
-- 回填值随列一起丢弃，其余记忆数据不受影响。
ALTER TABLE memories DROP COLUMN updated_at;
