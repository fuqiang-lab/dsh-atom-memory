# AMS · Agent 记忆系统

按《记忆系统设计说明书》v1.0 实现：单向量存储承载语义记忆，文件系统承载规则与 Skill，
二者通过统一检索层融合。SQLite + sqlite-vec 单文件存储，无外部服务。

## 安装与运行

```bash
pip install jieba sqlite-vec PyYAML      # 运行时依赖
pip install -e .                          # 可选：安装本包
python -W ignore -m pytest -q             # 237 个测试（含真实数据评测 8 项）
```

## 快速开始

```python
from ams import Config, Scope
from ams.service import Ams

config = Config(
    db_path="ams.sqlite3",
    embedding_dim=1024,
    side_llm_endpoint="http://side-llm.local/v1",   # 旁路 LLM，与会话 LLM 分开
    side_llm_model="side-model",
    session_llm_endpoint="http://main.local/v1",    # 仅用于启动校验：两者不得相同
)
scope = Scope(tenant_id="t1", user_id="u1")

with Ams(config, side_llm=my_side_llm, embeddings=my_embeddings) as ams:
    ams.add_fact("我花生过敏", scope)                        # §5.1 原子事实
    ams.add_lesson(task_context, scope, project_root=P)      # §5.2 经验教训（双轨）
    ams.add_procedural(trace, scope, success=True)           # §5.1.5 程序性记忆
    ams.record_procedural_outcome(memory_id, True)           # C2 命中回写
    ams.solidify_procedural(memory_id, scope, project_root=P)  # §5.3 固化

    result = ams.search("部署 故障", scope, project_root=P)     # §7 四路 + RRF
    block = ams.inject("部署 故障", scope, project_root=P)      # §8 上下文注入（role=system）

    ams.list_pending_approvals()                             # §10.3
    ams.resolve_approval(approval_id, "approved")            # §6.1 状态机
    ams.run_maintenance(project_root=P)                      # §6.5 + §6.8
```

`Ams` 只依赖两个注入点：`side_llm`（旁路 LLM）与 `embeddings`（嵌入模型）。
会话 LLM 从不进入本库——§9.1.3 的硬约束由"只有这两个注入点"结构性保证。

## 模块地图

| 说明书章节 | 实现 |
| :--- | :--- |
| §4.1–4.4 数据模型 | `storage/migrations/001_init.sql`、`memories/store.py`、`skills/model.py` |
| §4.5 实体链接 | `entities/{extract,store,linker}.py` |
| §5.1 原子事实 | `memories/{extract,store,writer}.py` |
| §5.1.5 程序性记忆 | `memories/procedural.py` |
| §5.2 经验教训 | `lessons/{context,extract,writer}.py`、`rules/` |
| §5.3 固化 + §6.1 状态机 | `skills/{pending,solidify}.py` |
| §6.3 更新 / §6.4 生命周期 | `skills/{update,lifecycle}.py` |
| §6.5 一致性校验 | `maintenance/consistency.py` |
| §6.7 并发 | `locking.py`（`{skill}/.lock`） |
| §6.8 调度 | `maintenance/scheduler.py` |
| §7 检索融合 | `retrieval/{semantic,bm25,entity_path,rule_path,fusion,pipeline}.py` |
| §8 注入 | `injection.py` |
| §9.1 LLM 角色 | `llm/provider.py`；注入点设计 + 配置校验 |
| §10 接口 | `service.py`（门面）、`queue.py` + `worker.py`（异步） |
| §11 工程注意 | 原子追加 SQL、临时文件 + rename、审批门禁、索引双写、启动时 `.pending/` 重建、容量淘汰维护任务 |
| §12 验收 | `tests/test_acceptance.py` |

## 关键设计决定

全部实现层判断记录在 `docs/adr/0001-foundation.md`（I1–I26）。最需要先读的几条：

- **I1** scope 缺省分量落库为空串（SQLite 唯一索引把 NULL 视为互不相等）。
- **I6** vec0 索引用 `tenant_id` 分区键 + cosine 距离（aux 列在 KNN 上不可过滤）。
- **I8** `idf` 下限截到 0（小语料下公式会变负、翻转排名）。
- **I16** 已决审批写 DB 索引、`.pending/` 只留待决事项。
- **I17** 审批门禁只拦 `global` + `status=active` 的写入。
- **I22** 队列失败退避重排，5 次后清理并把记录交还调用方。

## 真实数据评测

样本来自本机真实记忆库（`C:\Users\fuqia\.dsh\memory\memory.db`，1256 条 L2 摘要 / 679 个实体，
256 维 sqlite-vec 向量），只读导出 407 条摘要（25 个项目）+ 300 个实体 + 741 条同会话链接，样本 1408 KiB：

```bash
python bench/extract_real_fixture.py --projects 25 --episodes-per-project 20 --entities 300
python -W ignore bench/evaluate.py       # 打印指标
python -W ignore -m pytest tests/test_real_data_eval.py -q
```

| 指标 | 296 条样本 | 407 条样本 | §12.3 目标 |
| :--- | :--- | :--- | :--- |
| 身份检索 Recall@5（查询=摘要原文） | 1.0000 | 1.0000 | — |
| 关键词检索（80 探针）纯语义 Recall@5 | 0.8000 | 0.8656 | 基线 |
| 关键词检索（80 探针）四路融合 Recall@5 | 0.9938 | 0.9938 | ≥ 基线 ×1.2 |
| 比值 | 1.2422 | 1.1480 | 见下 |
| 误差下降（规模无关） | 96.9% | **95.4%** | — |
| 实体链接精确率（91 个含实体摘要） | 0.9286 | **0.9007** | ≥ 0.85 ✅ |
| 实体链接召回率 | 1.0000 | 1.0000 | ≥ 0.80 ✅ |

**比率指标的数学缺陷**：召回率天花板是 1.0，所以"融合/基线 ≥ 1.2"只在基线
≤ 1/1.2 ≈ 0.833 时可达成。样本扩到 407 条后语义基线升到 0.8656，比值上限只有 1.155，
1.2 倍**不可达**——这不是融合变差，而是指标失效。因此评测同时输出规模无关的
``error_reduction``（0.9535，即把语义路的漏检从 13.4% 压到 0.6%），
测试按基线高低在两种口径间二选一，既不用不可达门槛假装达标，也不放宽到无约束。

## 仍未覆盖

1. **源记忆变更的自动监听**（§6.3 触发条件 1）：`update_skill(trigger="source_changed")` 已实现，但没有任何接口修改既有记忆的内容，因此还没有触发点。
2. **启动时全量一致性校验**（§6.5）：能力在 `Ams.verify_consistency()`，是否在启动时调用由宿主决定——因为校验可能触发旁路 LLM，库不擅自增加启动延迟。
