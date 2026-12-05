# AMS · Agent 记忆系统

单向量存储承载语义记忆，文件系统承载规则与 Skill，
二者通过统一检索层融合。SQLite + sqlite-vec 单文件存储，无外部服务。

## 安装与运行

```bash
pip install jieba sqlite-vec PyYAML      # 运行时依赖
pip install -e .                          # 可选：安装本包
python -W ignore -m pytest -q             # 321 个测试（含真实数据评测 8 项）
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
    session_llm_endpoint="http://main.local/v1",    # 仅用于启动校验：query_llm_endpoint 不得与它相同
    decay_enabled=False,                            # 衰减默认关闭，关闭时排序与未实现前逐条一致
)
scope = Scope(tenant_id="t1", user_id="u1")

with Ams(config, side_llm=my_side_llm, embeddings=my_embeddings) as ams:
    ams.add_fact("我花生过敏", scope)                        # §5.1 原子事实
    ams.add_fact("我花生过敏", scope, source="manual")        # 用户显式要求记住 → 不被自动取代
    ams.add_lesson(task_context, scope, project_root=P)      # §5.2 经验教训（双轨）
    ams.add_procedural(trace, scope, success=True)           # §5.1.5 程序性记忆
    ams.record_procedural_outcome(memory_id, True)           # C2 命中回写
    ams.solidify_procedural(memory_id, scope, project_root=P)  # §5.3 固化

    result = ams.search("部署 故障", scope, project_root=P)     # §7 四路 + RRF
    block = ams.inject("部署 故障", scope, project_root=P)      # §8 上下文注入（role=system）
    ams.record_access([memory_id], background=False)          # 衰减要用的访问记录（显式）

    ams.forget_memory(memory_id, scope, reason="user")       # 遗忘：软删除（可恢复）
    ams.restore_memory(memory_id, scope)                     # 保留期内恢复
    ams.set_memory_expiry(memory_id, scope, "2027-01-01T00:00:00Z")
    ams.supersede_memory(old_id, scope, by_memory_id=new_id) # 系统自动取代（manual 受保护）
    ams.forget_scope(scope, hard=True)                       # 批量：首次只返回预览
    ams.forget_scope(scope, hard=True, confirm=True)         # 二次调用才真正执行
    ams.purge_memory(memory_id, scope, confirm=True)         # 硬删除：后端校验 confirm
    ams.run_forgetting_maintenance()                         # §2.4 五类清理与校验

    ams.list_pending_approvals()                             # §10.3
    ams.resolve_approval(approval_id, "approved")            # §6.1 状态机
    ams.run_maintenance(project_root=P)                      # §6.5 + §6.8
```

`Ams` 只依赖两个注入点：`side_llm`（旁路 LLM）与 `embeddings`（嵌入模型）。
会话 LLM 从不进入本库——§9.1.3 的硬约束由"只有这两个注入点"结构性保证。

## 管理接口（设置页 / 编辑 / 图谱 / 备份）

插件说明书 §13.7 标注为「需新增」的五个接口已在本库对齐，供 DSH 记忆插件的设置页
通过桥接进程调用：

```python
page = ams.list_memories(scope, page=1, page_size=20, query="花生",
                         memory_type=None, source="manual", status="normal")
ams.update_memory(memory_id, scope, "我对坚果过敏")     # ID / source 不变，重算 hash、向量、实体链接
graph = ams.export_graph(scope, max_nodes=200, min_edge_weight=1)   # 实体共现，节点上限硬编码 200
blob = ams.export_snapshot(scope, include_vectors=True)
ams.import_snapshot(blob, scope, mode="merge")           # replace 必须 confirm=True
```

`export_snapshot` 不含端点与密钥；`import_snapshot` 校验 schema 主版本与 scope 归属，
replace 模式在**库内**校验 `confirm=True`（UI 确认拦不住脚本）。实现见
`src/ams/management.py`，契约与示例见《DSH-Memory Plugin 设计说明书》§13.4–§13.9。

## DSH 插件

`dsh-atom-memory/` 是基于本库的 DeepSeek Harness 记忆插件（工具、提示词分层、确定性
规则、生命周期钩子、设置页「记忆」含「记忆后端」的模型端点配置）。端点留空时插件改用
DSH 当前默认模型抽取事实，再经 `add_facts` 写入本库；部署与运维见该目录下
`docs/DEPLOYMENT.md` 与 `docs/OPERATIONS.md`，设计映射见 `docs/DESIGN.md`。

仓库根的 `package.json` 是安装单元，安装它会连同本库（`src/ams`）一起进入 DSH profile：
DSH → **Plugins** → **Add plugin**，填 GitHub 地址
`https://github.com/fuqiang-lab/dsh-atom-memory`（或本地目录 `D:\Coding\dsh-atom-memory`）。
本机仍需 Python 3.11+ 与 `jieba`、`sqlite-vec`、`PyYAML`。

## 宿主循环契约

库内不内置定时器（§6.8），后台写入与访问记录都是**入队**，需要宿主驱动。周期由配置声明、
由 `drain_due()` 判定，不散落在宿主代码里：

```python
while running:
    if ams.drain_due():        # config.task_drain_interval_s，默认 5 秒
        ams.process_tasks()    # 领取 → 执行 → 完成即物理删除
```

- `add_fact/add_lesson(background=True)`、`inject(..., record_access=True)` 都只是入队；
- 访问记录入队超过 `access_record_queue_cap` 时**跳过**本次记录——宁可少记，也不让写量无限增长；
- 要即时生效就用 `ams.record_access(ids, background=False)`：同步单条 UPDATE，不经过队列。

## 遗忘与衰减配置默认值

| 配置项 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `decay_enabled` | `False` | 衰减总开关；关闭时排序与未实现衰减前逐条一致 |
| `decay_half_life_days` | `30.0` | 冷热权重的半衰期：一个月不用，冷热分减半 |
| `decay_access_saturation` | `5.0` | 访问频次的饱和点：再多的次数也不再加分 |
| `decay_weight` | `0.35` | 冷热与频次的混合权重（冷热占比） |
| `decay_scale_min` / `decay_scale_max` | `0.6` / `1.0` | 乘子上/下界；最冷记忆只降到 0.6 倍，不会接近零 |

| 配置项 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `soft_delete_retention_days` | `30` | 软删除保留期；隐私请求跳过它，下次清理直接物理删除 |
| `orphan_entity_retention_days` | `180` | 孤实体保留期，必须 ≥ 软删除保留期的 2 倍（启动期校验） |
| `forget_batch_preview_threshold` | `50` | 批量遗忘影响行数超过它时，首次调用只返回预览 |
| `access_record_queue_cap` | `1000` | 访问记录入队上限，超限即跳过记录 |
| `task_drain_interval_s` | `5.0` | 宿主驱动队列的建议周期（`drain_due()` 用它判定） |

## 模块地图

| 说明书章节 | 实现 |
| :--- | :--- |
| §4.1–4.4 数据模型 | `storage/migrations/001_init.sql`、`storage/migrations/002_forgetting.sql`、`memories/store.py`、`skills/model.py` |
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
| 遗忘与衰减（增量指令） | `memories/store.py`（四形态）、`entities/store.py`（链接迁移）、`retrieval/{visibility,decay}.py`、`maintenance/forgetting.py` |

## 关键设计决定

全部实现层判断记录在 `docs/adr/0001-foundation.md`（I1–I46）。最需要先读的几条：

- **I1** scope 缺省分量落库为空串（SQLite 唯一索引把 NULL 视为互不相等）。
- **I6** vec0 索引用 `tenant_id` 分区键 + cosine 距离（aux 列在 KNN 上不可过滤）。
- **I8** `idf` 下限截到 0（小语料下公式会变负、翻转排名）。
- **I16** 已决审批写 DB 索引、`.pending/` 只留待决事项。
- **I17** 审批门禁只拦 `global` + `status=active` 的写入。
- **I22** 队列失败退避重排，5 次后清理并把记录交还调用方。
- **I33** `source`（manual/auto）与 `attributed_to` 正交：取代只保护用户显式写入的记忆。
- **I37** 软删除的链接迁移是单条 UPDATE（移除 + 追加 + 计数递减 + 幂等守卫）。
- **I39** 物理删除只有 `hard_delete(confirm=True)` 一条路径，没有免确认入口。
- **I42** BM25 索引指纹含"不可见状态计数"，否则软删后内存索引会残留已遗忘文档。
- **I43** 衰减只乘在融合后的最终分数上，`rrf_fuse` 不动；默认关闭且最冷不低于 0.6 倍。
- **I44** 读路径默认不写库：访问记录要显式开启，入队还有上限兜底。

**兼容策略**：系统尚未上线，因此不做兼容层——接口调整直接替换，不保留转发方法或别名（I39、I46）。
上线之后才需要开始考虑弃用周期。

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
3. **遗忘维护的定时驱动**：`maintenance/forgetting.py` 的五个任务可独立或一次性触发，但库内不内置定时器（与 §6.8 既有约定一致），周期由宿主 cron / 事件循环负责。
4. **访问记录的落库时机**：默认不记录（读路径只读）。要给衰减喂数据，用
   `ams.record_access(ids, background=False)` 同步写，或 `inject(..., record_access=True)`
   入队后由宿主调用 `process_tasks()`——队列同类待办超过 `access_record_queue_cap` 时会跳过记录。
5. **衰减参数的调参依据**：默认值（半衰期 30 天 / 饱和点 5 / 最冷 0.6 倍）是保守取值，没有离线评测支撑——`bench/` 目前只评测召回与实体链接，没有“顺序合理性”的标注数据。
