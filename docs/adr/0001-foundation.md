# ADR-0001 基础选型与接口契约

- 状态：已接受
- 依据：《记忆系统设计说明书》v1.0 + 2026 年 5 组问题裁决
- 影响范围：§4.1、§4.5.4、§5.1.5、§5.2、§5.3、§6.1、§6.3、§6.5、§7.1、§7.1.1、§7.1.2、§7.2.1、§9.2、§10、§12.3

## 1. 存储与并发（组 B）

| 决策 | 内容 |
| :--- | :--- |
| 存储引擎 | SQLite + `sqlite-vec`（`vec0` 虚拟表）；扩展不可用时降级为 BLOB + 应用层余弦 |
| 并发 | WAL + `busy_timeout=5000` + `BEGIN IMMEDIATE`；`linked_memory_ids` 追加与 `mention_count+1` 单条 SQL 完成；`database is locked` 有界重试 3 次 |
| BM25 | 应用层自建倒排索引，内存驻留、增量更新、定期全量重建 |
| 中文分词 | 本地 jieba（`-W ignore` 抑制 pkg_resources 告警）；项目级词典 `{project}/.agents/dict.txt` |
| 链接容量淘汰 | 写入路径只打 `truncated_pending=true`，淘汰由维护任务异步执行 |

**验证纪要**：`sqlite-vec 0.1.9` 的 `vec0(memory_id TEXT PRIMARY KEY, embedding FLOAT[N])` + `WHERE embedding MATCH ? AND k=?` 在本机 Python 3.14.5 / SQLite 3.50.4 下实测可用；`json_insert(linked,'$[#]',?)` 与 `mention_count+1` 同语句实测可用。

## 2. 接口与边界（组 A）

- 交付形态：Python 库，进程内，不内置网络层。
- 审批回调：`ApprovalCallback` Protocol 注入，库不感知传输方式。
- 异步写入：SQLite `task_queue` 表承载，任务完成即物理删除，重启扫描重放。**待办队列 ≠ 审计历史**（不违反 §1.2）。
- scope：调用方每次显式传入，禁止隐式上下文注入；库只校验格式与执行过滤，鉴权由 Agent 运行时前置完成。
- 异常层级见 `ams.errors`：`InvalidScopeError` / `SchemaValidationError` / `StorageUnavailableError` / `LLMUnavailableError` / `ApprovalNotFoundError` / `ApprovalRequiredError`。

## 3. 数据模型（组 C）

- `procedural_memory` payload 新增 `task_type` / `steps` / `hit_count` / `success_count` / `last_hit_at` / `source_episode_ids`。
- 固化触发：`hit_count >= solidification_threshold` 且 `success_count / hit_count >= success_rate_threshold`（默认 0.8）。
- 检索路径**不回写**计数；新增接口 `record_procedural_outcome(memory_id, success)` 由 Agent 运行时在任务结束后调用。
- 新增写入管道 §5.1.5 `add_procedural(trace, scope, success)`，来源是 Agent 运行时的执行轨迹。
- `TaskContext` 由 Agent 运行时构造，`outcome ∈ {success, failure, partial}`；记忆系统不自行判定成败。
- `attributed_to ∈ {user, agent, system, external}`。

## 4. 检索（组 D）

- top-N：`top_n_semantic=50`、`top_n_bm25=50`、`top_n_entity=50`、`top_n_rule=20`（且 ≤ `rule_injection_cap`）。
- `sim(q, e) = max_{qe ∈ Q_ents} cosine(embed(qe), embed(e))`，是查询实体对匹配实体的相似度。
- 软上限："第二名" = 排除被限幅条后的最高分；启用条件 = 某条在 ≥3 路进入 top-10；`score = min(score, 1.5 × second_highest)`。
- 规则路关键词 = jieba 分词后的实词（n/v/a 前缀词性）+ 停用词过滤，与 `Q_ents` 不等价。
- `degraded` 由布尔改为 `list[str]`，取值如 `entity_extraction_timeout` / `task_type_inference_timeout`。

## 5. Skill 与一致性（组 E）

- 审批状态四态：`pending` / `approved` / `rejected` / `timeout`；`timeout ≠ rejected`（只有 rejected 累计到"连续被拒 3 次暂停固化"）。
- 一致性校验元数据放旁挂文件 `{skill}/.consistency.json`（`source_hash` / `skill_content_hash` / `last_checked_at` / `schema_version`），不混入 frontmatter。
- 新增 `restore_skill(skill_name, scope_level)`：项目级直接恢复 `active`，全局重新进入 `pending_approval`。
- SKILL.md 正文成为硬契约：`## Steps`（有序列表，编号从 1 连续）+ `## Notes`（可空但标题必须存在），固化时校验，不合格拒绝落盘；破坏性更新判定基于解析后的 Steps 数组。

## 6. 实现层自定契约（说明书未覆盖，实现所需）

| # | 决定 | 理由 |
| :--- | :--- | :--- |
| I1 | scope 的 `user_id` / `agent_id` / `project_id` 缺省落库为空串，不用 NULL | SQLite 唯一索引把 NULL 视为互不相等，`project_id IS NULL` 的全局记忆无法按 hash 去重；`Scope` 对外仍以 `None` 表示全局 |
| I2 | 主表 `vector` BLOB 与 `vec_*` 索引双写 | BLOB 是索引重建来源，也是 sqlite-vec 缺失时的检索路径；两处任缺其一都会让降级不可用 |
| I3 | `approvals` / `skills` 表是**文件状态的索引**，权威数据是 `request.json` / `SKILL.md` + `.consistency.json`；启动时全量扫描重建 | §11 #12 要求重启恢复；文件是 Agent 运行时可见的事实源，表只做查询加速 |
| I4 | 同 scope 内 `canonical_name` 唯一（唯一索引） | 并发写入下防止同一实体被重复创建；相近但不同名的实体仍各自成记录（§4.5.7 不做别名合并） |
| I5 | 时间统一 UTC ISO8601 文本（`2026-12-05T10:00:00Z`） | 便于字符串比较排序，且与 frontmatter 示例一致 |
| I6 | vec0 索引表用 `tenant_id TEXT PARTITION KEY` + `distance_metric=cosine` | 实测 0.1.9：KNN 上对普通 aux 列过滤直接报 "illegal WHERE constraint"，只有分区键可过滤；恰好对应 §4.5.6 租户硬隔离。cosine 距离 = 1 - 余弦，与降级路径口径一致 |
| I7 | 语义路 KNN 过采样 5 倍（`KNN_OVERSAMPLE`）后再按剩余 scope 分量与 `memory_type` 过滤 | 分区键只覆盖租户，不过采样会在过滤后不足 N 条 |
| I8 | `idf(e)` 下限截到 0 | 小语料下 `log(N/(1+mention_count))` 为负，负权重会把排名整体翻转；副作用是 N=1 时实体路不产出候选（已用测试固化） |
| I9 | 实体匹配仍用应用层余弦（`entities` 规模小，且需要逐实体的 `mention_count` 算 idf）；`vec_entities` 索引目前只做同步与回填 | 避免为实体路引入分区键 + 过采样的第二套口径；`entities` 上一万行后再切 KNN |
| I10 | BM25 的 df / N / 平均文档长度在"当前 scope 命中的文档子集"上重算 | 作用域是 filter 不是 boost（§14 第 5 条）；用全局统计配作用域过滤会让同一文档在不同租户下得分不同。代价是每次查询扫一遍 scoped 文档，`doc_count` 上万后需要按租户分片 |
| I11 | 检索预算的单位定为字符数（`DEFAULT_BUDGET_CHARS=4000`） | §7.3 只给了比例没给单位；规则 30% / 记忆 70% 按字符切分，`severity=high` 的教训优先占位 |
| I12 | 规则条目与记忆共用一套 RRF 打分，融合后按 ID 空间分流到 `rules` / `memories` | 同时满足 §7.2（`w_rule=1.5` 参与融合）与 §7.3（规则独立 30% 预算、命中即整条注入）；`rule_id` 不上表，与 `mem_*` 不会碰撞 |
| I13 | 项目特有标识只认 `scope.project_id` 与项目目录名（长度 ≥3） | §5.2 说"含仓库名/内部服务名"走项目级，但说明书没给仓库名来源；猜仓库名会把该留在项目里的教训写进全局库 |
| I14 | 同 `rule_id` 再次写入时覆盖正文，沿用原 `created_at` 与 `source_memory_ids` | 规则文件没有版本字段（区别于 SKILL.md 的 semver），覆盖 + 保留溯源是唯一不丢信息的做法 |
| I15 | 全局教训落库时强制 `project_id=''`，`scope` 带 project_id 直接抛 `SchemaValidationError` | §5.2 双轨分流的前提：项目级教训不进 memories，进来的一律是全局 |
| I16 | 已决审批（approved/rejected/timeout）写入 DB `approvals` 表；`.pending/{name}/` 只保留待决事项 | 已批准后草稿离开暂存区，§10.3 `check_approval` 仍要能回答状态；同时保住 §14 第 8 条"暂存区只承载待决事项" |
| I17 | 审批门禁只拦 `scope_level=global` 且 `status=active` 的写入 | `.pending/` 里的草稿本来就是 `pending_approval`、没有审批人；对草稿设同样的门禁会把审批流程本身堵死 |
| I18 | 项目级 Skill 落盘时 `source_memory_ids` 自动并入被固化的记忆 ID | §5.3 未明说草稿的溯源来源，固化输入就是那条 procedural_memory |
| I19 | 程序性记忆不做实体链接，直接写 `entity_link_status='skipped'` | §7.1 的检索候选池只含 `atomic_fact` / `lesson`，给程序性记忆抽实体是纯成本；`skipped` 也避免它永久留在 `pending` 的重试扫描里 |
| I20 | `success=False` 的轨迹默认不写入，需要时用 `store_failed=True` 显式存为 `outcome='failure'` | 失败的轨迹不是可复用流程；写进来只会污染 §5.3 的固化候选与成功率统计 |
| I21 | 程序性记忆去重按"步骤动作+命令的规范文本"算 hash，而不是按 `description` | 同一流程换个描述措辞不该产生第二条记忆；判等应该落在可执行的步骤上 |
| I22 | 队列失败按退避重排，连续失败 `MAX_ATTEMPTS=5` 次后由 `purge_exhausted()` 清理并把记录交还调用方 | §1.2 不允许审计层，所以失败记录不能留在表里；但直接静默丢弃又会丢数据，故清理时返回记录供调用方写日志 |
| I23 | 一致性校验的哈希与时间存旁挂 `.consistency.json`（`source_hash` / `skill_content_hash` / `last_checked_at` / `schema_version`） | 组 E 裁决 E2：frontmatter 会被 Agent 发现机制解析展示，运维元数据不混进去；两次校验之间内容与源记忆都没变就完全跳过 LLM |
| I24 | 一致性校验的"步骤漂移"只产出 `needs_update` 标记，不直接重写 Skill | 重写属于 §6.3 更新维护（含 semver 递增与破坏性更新重新审批）；校验与更新分开才不会被一次扫描改坏全局 Skill |
| I25 | 同一 Skill 的并发更新用文件锁 `{skill_dir}/.lock`（`O_CREAT\|O_EXCL` + 有界重试 + 陈旧锁回收） | §6.7 明确要求；不用 DB 事务是因为更新流程跨"读文件 → 调 LLM → 写文件"，等 LLM 时持有写事务会把整库堵住 |
| I26 | `source_memory_ids: []` 不算缺字段，`parse_skill` 只在字段缺失或空串时报错 | 源记忆被删光的 Skill 仍需可解析，交给一致性校验判"源全部失效 → deprecated"，而不是判 frontmatter 非法 |
| I27 | 检索预算与注入长度都用字符数计量（`DEFAULT_BUDGET_CHARS=4000`、`MAX_ENTRY_CHARS=600`），超长条目截断并追加 `…（已截断）` | §7.3/§8.2 只给了比例与"截断并标注"的要求；标注是必需的——否则模型会以为读到的是完整内容 |
| I28 | 启动时只做 `.pending/` → `approvals` 索引重建，不做全量一致性校验 | §6.5 要求启动校验，但校验可能调用旁路 LLM；库不擅自把启动延迟交给 LLM，改为暴露 `Ams.verify_consistency()` 由宿主决定时机 |
| I29 | 废弃 Skill 的过滤责任在 Agent 运行时：库只保证 `status=deprecated` 写入 frontmatter 且文件保留 | §11 #15 的应对是"文档明确要求 Agent 侧过滤"，运行时不归本库管（§1.2 非目标） |
| I30 | 实体链接容量淘汰由维护任务执行（`Scheduler.run_entity_eviction`），淘汰按 `created_at` 保留最新、已删除记忆的链接优先淘汰 | §4.5.4 的容量上限 + B4 的"写入只打标记"；把淘汰放进写入路径会引入一次全量排序，写放大一个数量级 |
| I31 | 遗忘四形态用 `memories` 列表达：`expires_at` / `superseded_by`+`superseded_at` / `forgotten_at`+`forget_reason`+`retention_until` / 物理 `DELETE`，不建独立表 | 四者的可逆性与触发者不同，但都是单条记忆的可见性属性；独立表会把"这行能不能返回"变成四路检索都要加的 JOIN |
| I32 | 软删除时把 `retention_until` 一次算好（普通 = 遗忘时刻 + `soft_delete_retention_days`；隐私请求 = 遗忘时刻） | 保留期清理退化为 `retention_until <= now` 的索引扫描；每次现算的话，改配置会追溯影响已遗忘的记忆 |
| I33 | `source` 与 `attributed_to` 正交，新列默认 `'auto'`，只有 Agent 运行时明确传 `'manual'` 才记 `manual` | 取代检测只保护"用户显式要求记住"的记忆；默认值让现有调用方行为零变化（P0 裁决 B①） |
| I34 | down 迁移与 up 脚本同序号存于 `migrations_down/`，回滚只把 `user_version` 改小 | 不引入迁移框架；回滚前先校验全部 down 脚本齐备，拒绝对半回滚（比拒绝回滚更危险） |
| I35 | `MemoryRecord` / `EntityRecord` 读新增列走 `row_field`（缺列返回默认值） | 迁移前的结果集（只含旧列）仍要能读成记录，"老数据可读"是 P1 验收项 |
| I36 | 衰减参数进 `Config`：`decay_*`、`soft_delete_retention_days`、`orphan_entity_retention_days`、`forget_batch_preview_threshold`；默认 `decay_enabled=False`、`decay_scale_min=0.6` | 关闭时检索逐条不变；温和下界保证"最冷记忆不被压到接近零"，且启动期校验拦住错配 |
| I37 | 链接迁移三条 SQL 都写成单条 UPDATE：`forget_link`（移除+追加+递减）、`restore_link`（反向，超容量只打 `truncated_pending`）、`purge_link`（两列表都清，只在有效列表命中时才递减）。数组为空的边界用 `COALESCE(json_group_array(...), '[]')` | 单语句才不需要"先读后写"，也不会被并发的 `append_link` 覆盖；`json_group_array` 对空集返回 NULL 会破 `CHECK(json_valid)`，必须兜底 |
| I38 | 恢复时若链接数超过容量上限，仍然恢复并打 `truncated_pending`，交给既有淘汰任务 | "有效记忆一定有链接"比"链接数组不超限"更重要：后者靠维护任务兜，前者破了就是检索漏召 |
| I39 | 物理删除只有一条路径：`hard_delete(memory_id, scope, confirm=True)`，**不保留**任何免确认入口（历史 `delete_memory` 已删除）；硬删除同时清空两个链接列表 | 系统未上线，兼容代价为零；留一条免确认入口等于 §2.5 的防线可被脚本绕过，而"两条删除路径"是长期维护里最容易腐化的地方 |
| I40 | 批量遗忘：`hard=True` 或影响行数 > `forget_batch_preview_threshold` 时，首次调用返回 `status='preview'` 且零副作用；单条硬删除缺 `confirm` 直接抛 `SchemaValidationError` | UI 确认拦不住脚本，确认标志必须在后端校验；预览与执行分成两次调用才可能让人真的看一眼 |
| I41 | 单条遗忘操作强制作用域归属校验（4 分量全等，不一致抛 `InvalidScopeError`）；维护任务用 `Scope.from_columns` 从行复原 Scope 再调用 | 跨作用域遗忘必须是权限错误而不是"没找到"；维护路径天然全等，不需要第二条旁路 |
| I42 | `Bm25Index` 的文档集指纹加入"已遗忘/已取代/有过期时间 的行数 + 最晚过期时间" | 遗忘改写已有行而不改行数，只用 `count(*)` 会让内存索引继续把已遗忘文档当可见 |
| I43 | 衰减公式 `scale = min + (max-min) × (w×recency + (1-w)×usage)`；`max` 只在冷热与频次都饱和时取到 | 一个公式同时表达"陈旧降权""常用加权""衰减强度""最冷下限"；新写入但从未使用 ≠ 满分 |
| I44 | 访问记录默认**不从读路径写库**：`inject(record_access=False)`；需要时显式开启，或调 `record_access(ids, background=False)` 同步落库。入队模式下同类待办超过 `access_record_queue_cap`（默认 1000）即跳过本次记录 | 读路径偷偷写库是最容易在半夜咬人的行为；本库没有后台线程，队列没人驱动时宁可暂停记录也不能让写量无限增长 |
| I46 | 不留"以后可能用到"的接口：本轮写完即删掉未使用的工具函数与兼容转发方法，接口调整直接替换而非叠加别名 | 系统尚未上线，死代码是最贵的一类维护成本；等到上线后再收紧就得付迁移代价 |
| I45 | 溯源处置按 P0 裁决 A 分层：软删/过期/取代造成的"不可见"只在维护任务里**告警**（`check_provenance`），物理删除后仍走 §6.5 的"源全部失效 → deprecated" | 事实失效不代表派生结论失效；但行已被物理删除时源不可恢复，说明书的原行为仍然成立 |
| I47 | 队列驱动周期进配置（`task_drain_interval_s`，默认 5 秒），由 `Ams.drain_due()` 判定；库内仍不建定时器 | 写死周期是宿主与库之间的隐式契约，最容易改了一边忘了另一边；有默认值 + 有判定点才叫"可配置" |

## 7. 遗留待定（不阻塞当前开发）

1. 离线评测集来源（§12.3 的检索相关性、实体链接精确率/召回率均依赖它）。
2. 会话 LLM 零调用的验证方式：库侧只能断言"未使用会话端点"，需要 Agent 运行时配合做端点级 mock。
