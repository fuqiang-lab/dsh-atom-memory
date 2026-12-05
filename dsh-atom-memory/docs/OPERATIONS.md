# 运维手册

记忆是增强能力，不是关键路径：**任何记忆侧故障都不得阻塞会话**。本手册按"看到什么 →
查什么 → 做什么"组织。

## 1. 健康与日志

Host 日志统一前缀 `atom-memory:`：

| 日志 | 含义 |
| :--- | :--- |
| `active (prompts=v1, rules=4, settings=on, scope=dsh/local)` | 插件激活成功 |
| `spawning AMS sidecar: ...` | 首次启动 Python 子进程 |
| `AMS backend ready (openai embeddings, http extraction)` | 后端可用及降级状态 |
| `backend unavailable at startup: ...` | 后端启动失败，插件以降级模式运行 |
| `pre-injected N memory item(s)` | 首轮预注入成功 |
| `accepted N fact(s) from rules/memory_add` | 异步写入已入队 |
| `flushed N buffered message(s) (reason)` | 缓冲兜底写入 |
| `backend settings saved (extraction=dsh\|endpoint)` | 设置页保存了「记忆后端」，sidecar 已重启 |
| `DSH extraction produced N fact(s) from M message(s)` | Host 用 DSH 默认模型抽取并写入 |
| `DSH extraction found no fact in M message(s)` | 抽取判定这批消息没有可长期保存的事实 |
| `DSH 抽取调用失败` | DSH 模型不可用；本批消息不写入（不再退化为按行抄写） |
| `dropping N fact(s) after K failed retries` | 重试耗尽，数据丢弃（内存队列） |
| `session <id> ended with N unconfirmed write(s)` | 会话结束时有未确认写入 |

设置页 `?action=health` 返回：

```json
{
  "ok": true,
  "backend": { "available": true, "detail": "" },
  "scope": { "tenant_id": "dsh", "user_id": "local" },
  "providers": { "embedding": "hash", "side_llm": "heuristic", "degraded": ["embedding", "side_llm"] }
}
```

`degraded` 非空是**配置状态**，不是故障：说明当前用的是离线回退实现。要消除它，按
`docs/DEPLOYMENT.md` §2 配置嵌入与旁路 LLM 端点。

## 2. 写入链路

```
memory_add / 确定性规则 / 缓冲 flush
  → add_fact(background=true)  （入 AMS task_queue，立即返回 accepted）
  → job_id 记入 pending_writes
  → Host 每 bridge_drain_interval_ms（默认 5s）调用 drain → AMS process_tasks()
  → 抽取、去重、嵌入、写库；数秒后 search 可见
```

- **写入后立刻检索不到**是设计语义，不是故障。
- `pending_writes` 会由下一次 `memory_search` 的同文本命中移除；会话结束仍存在时只记
  warning（§5.4）。
- `add_fact` 失败（存储不可用）进入内存重试队列：上限 100 条、最多重试 3 次；超过后
  丢弃并记 error。**丢失的是未入队的内容，已入队的内容由 AMS task_queue 重放。**

## 3. 读取链路

- 首轮预注入：`agent/pre-step` 中限时 `search_timeout_seconds`；超时/失败只写状态行，
  会话继续。P99 目标（§9.3）在真实部署中取决于 AMS 与嵌入端点；离线哈希嵌入通常远低于
  500ms，远程嵌入可能超过，可增大 `search_timeout_seconds`。
- 工具检索：每会话上限 `search_max_per_session`；超出返回
  `{"error":"search_limit_reached"}`。相同 query 在 60s 内命中缓存。
- 超时且存在上次结果时返回上次结果并标记 `stale:true`；LLM 会看到"可能过期"的提示。
- `degraded` 原样透传，状态层追加"结果可能不完整"。

## 4. 规则维护

`rules.yaml` 是数据文件，改完不需要改代码，但需要重载插件（重启 DSH）。

- 规则四类：偏好、身份、约束、显式要求记忆。`enabled: false` 可临时关闭单条。
- 误命中代价：一次抽取任务（AMS hash 去重会吸收重复）；漏命中由 LLM 的 `memory_add`
  与会话结束兜底 flush 补偿。
- 新增规则时先在测试里跑 `tests/rules.test.mjs` 的样例，确认不会把疑问句写进去。

## 5. 提示词版本

- 修改提示词 = 新增文件 `strategy_v2.md` / `dynamic_v2.md`，旧版本保留。
- 配置 `prompt_version: v2` 生效；评测时固定版本，避免提示词变更污染结果。
- 稳定层建议 ≤ 400 tokens、动态层 ≤ 200 tokens（§3.3.1）。动态层只放"已预注入的记忆
  摘要"，状态行放在 runtime context，避免 system prompt 每步重写。

## 6. 数据保存与恢复

- **导出**：设置页 → 保存与恢复 → 勾选隐私确认 → 导出。导出文件包含个人记忆，禁止上传
  到不可信位置。
- **导入 merge**：按 hash 去重，保留现有数据；适合迁移与合并。
- **导入 replace**：清空当前 scope 后全量导入。必须输入 `确认替换`，且 AMS 侧再次校验
  `confirm=True`；任何脚本绕过 UI 也会被后端拒绝。
- 导入前建议先导出一份当前快照。`import_max_file_size_mb` 默认 2048 MB。

## 7. 故障处置

| 场景 | 处置 |
| :--- | :--- |
| 后端持续不可用 | 先看输入框上方与设置页的提示：缺 Python 依赖时插件会列出包名和安装命令；否则查 Python 路径、`ams_lib_path`；重启 DSH 后新会话再试 |
| 数据库损坏/维度不符 | 先导出（若可读），再用新的 `ams_db_path` 重建；旧文件保留待排查 |
| `pending_writes` 堆积 | 检查 drain 是否执行（Host 日志/`queue`），确认 AMS `process_tasks` 无异常 |
| 搜索次数总是不够 | 调大 `search_max_per_session`，或让模型复用缓存查询 |
| 记忆过多导致上下文压力 | 降低 `preinject_max_results`；清理过期/被取代记忆（设置页删除） |
| 设置页操作无响应 | 看 Host 日志 `settings request failed`；确认 `/api/atom-memory` 返回体 |
| 依赖装不上 / `deps_install_failed` | 设置页「Python 运行环境」里有 pip 日志尾部：常见是没网、平台没有 onnxruntime wheel（只影响本地模型）、或 `python -m venv` 缺 ensurepip（会退回 `--user`）。内网可关掉 `ams_auto_install_deps`，把 `ams_python_venv` 目录整体拷贝过来 |
| 下载本地模型报 `WinError 10060` / `Connection reset` | 说明当前源不可达：保持「自动」（默认先走 `hf-mirror` 再走 Hugging Face），或指定「HF 镜像」；内网填「自定义下载链接」。错误信息会列出每个源的地址与原因 |
| 下载报「收到的是 HTML 页面 / 不是权重文件」 | 下载源填成了仓库网页：链接要填到 `…/resolve/<分支>/` 这一级目录（`custom` 时检查 `ams_local_embedding_source_url`）。老版本存下的网页文件会被自动识别为"未安装"，点一次「下载模型」即可重下 |
| 重算报 `INVALID_PROTOBUF` | 同上：磁盘上的 `model.onnx` 不是真的 ONNX。升级后状态会显示"未安装，缺少 model.onnx"，下载即修复 |
| 本地模型没用上（`providers.embedding = hash`） | 看 `providers.embedding_detail`：未安装 → 设置页点「下载模型」或把 `model.onnx`/`vocab.txt` 放进 `local_embedding.dir`；缺 onnxruntime → `pip install onnxruntime`；`mode: off` → 改回 `auto` |
| 换向量模型后检索变差 | 点「重算全部向量」（`backend_reembed`）：旧模型产出的向量与新模型不可比，必须整体重算 |
| 「读取模型列表」失败 | `HTTP 401/403` 是密钥问题（草稿里留空的 Key 会回落到已保存的 Key）；超时说明 Host 无法直连该端点；「端点返回的不是 JSON」或 `404` 说明该服务不提供 OpenAI 兼容的 `/models`，直接手填模型 id 即可 |

## 8. 重置

1. 在设置页导出快照（可选）。
2. 退出 DSH，确认没有会话在运行。
3. 删除 `ams_db_path` 指向的 SQLite 文件（以及 `-wal`/`-shm`）。
4. 重启 DSH，新会话会创建空库。

**不要**在 DSH 运行中删除数据库文件；sidecar 持有连接，行为不可预期。

## 9. 性能建议

- 生产配置真实嵌入端点；哈希嵌入只适合离线/首次体验。
- 旁路 LLM 与嵌入端点尽量在同一网络区域，减少 `add_fact` 抽取延迟。
- 会话越长，缓冲越大；`fact_buffer_max_messages` 控制单次兜底写入量，默认 20 条。
- 图谱节点上限硬编码 200（§13.5.3），`graph_max_nodes` 只能调小，不能放大。
