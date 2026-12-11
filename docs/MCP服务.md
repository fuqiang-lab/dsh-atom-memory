# MCP 服务（Agent 对接接口）

`ams-mcp` 是记忆系统的 MCP（Model Context Protocol）服务端，走 stdio，逐行 JSON-RPC 2.0。
§0 把交付面定为"CLI + JSON，界面归 DSH 插件"，这个服务就是那层接口：每个工具调用的是
CLI 调的同一个库函数，因此 Agent 和操作员对同一个问题不会得到两个答案。

```
ams-mcp --db ams.sqlite3                 # 只读：9 个工具（含 hook_brief / hook_extract）
ams-mcp --db ams.sqlite3 --allow-write   # 外加 6 个 memory_* 写工具和 3 个 hook 写工具
```

## 会话记录（L0）

hook 写入的不是"一条事实"，而是**会话记录**：`<db 同目录>/sessions/<project>/<session>.md`，
只追加、不原地改。事实的 `fact_sources` 指向这个文件里的字符区间，所以引用是能打开的；
`ams.sqlite3` 只是派生层，可以重建，而记录是它的原文。

| 工具 | 触发 | 写什么 |
|---|---|---|
| `hook_brief` | 会话启动 | 不写。活跃任务、近期工作、一跳上下文、最新检查点 |
| `hook_turn` | 轮次稳定 | 本轮人类请求 + 助手结论；`messages` 只接受 `user`/`assistant`，工具输出与思考按**形状**拒绝 |
| `hook_snapshot` | 压缩之前 | 可见对话的压缩前快照 + 一条签名事实，并顺手重跑 L4 归纳（纯 SQL，不调模型，幂等） |
| `hook_remember` | 用户说「记住…」 | 指令按用户原话落成一段记录，再由旁路模型抽成事实 |
| `hook_extract` | — | 不写。只跑抽取，用于确认"这条指令会被存成什么" |

三条实现约定：

1. **追加不动旧块。** 每次写入是一个"轮次"（段切分的硬边界），块 id 由位置推导
   `<session8>-t<轮次>-b<序号>`；只要前面不变，已有事实的偏移与哈希就不变。`block_hash`
   先 strip 尾部空白，这是两次追加之间哈希稳定的前提。
2. **重试不重复。** 每轮标题带 `<!-- ams <marker> -->`；重复写入在原文件里查到自己的
   marker，就把上次写的块原样返回，而不是再追加一轮。
3. **记录先落盘，事实后派生。** 抽取失败只返回 `extracted: false` 和原因，记录照样在；
   之后 `ams ingest --extract` 能从文本重新派生，不必相信模型的记忆。

## 协议

| 方法 | 说明 |
|---|---|
| `initialize` | 握手。返回协议版本、能力与 `serverInfo`（刻意不带 `instructions`，见下） |
| `notifications/initialized` | 通知，无响应 |
| `ping` | 心跳 |
| `tools/list` | 工具目录，按 `--allow-write` 过滤 |
| `tools/call` | 调用一个工具 |
| `resources/list`、`prompts/list` | 返回空列表（声明"没有"，而非"不认识"） |

**版本协商**：只回自己实现的版本（`2024-11-05` / `2024-10-07` / `2024-06-18`）。
客户端要一个没实现的版本时，答最新的已实现版本，不答"是"——答应了却调不到方法是更糟的失败。

**为什么不带 `instructions`**：MCP 客户端会把 `instructions` 变成一段系统提示词。这个服务的
工具词汇是给操作员看的——项目、围栏、墓碑、边、覆盖度——模型不需要、也不应该用它来思考存储。
对模型暴露的是 DSH 插件注册的四个工具（`memory_read` / `memory_search` / `memory_add` /
`memory_lookup`），插件同时用 `ctx.tools.restrict()` 把 `mcp__ams__*` 与 `mcp__ams_writer__*`
从每个 agent 上遮掉。因此这里不再输出 `instructions`：否则两个服务会各贡献一段同样的文字，
且其中用裸名提到 `memory_recall`——那是模型调不到的名字。

## 工具

只读（默认可用）：

| 工具 | 等价 CLI | 说明 |
|---|---|---|
| `memory_recall` | `search --pack` | 默认入口：检索 + 打包 + 记日志，带覆盖度声明与并列矛盾 |
| `memory_next_step` | `next` | 实时派生"什么阻塞、什么可做"，不读视图 |
| `memory_search` | `search` | 只要 id 与分数，不打包 |
| `memory_fact` | `show` | 三轴状态、证据、边、日志 |
| `memory_views` | `views` | L4 视图（配方 + 证据 id，非散文） |
| `memory_status` | `status` | 一致性指标、悬空边、人工队列 |
| `memory_query_log` | `qlog` | 最近查询与在线指标 |

写（需 `--allow-write`）：

| 工具 | 等价 CLI | 说明 |
|---|---|---|
| `memory_ingest` | `ingest` | 切块；`extract=true` 才抽事实（需旁路 LLM 环境变量） |
| `memory_remember` | —（库函数） | Agent 断言一条事实，**必须带块锚点**；归因为 `agent` |
| `memory_consolidate` | `views --consolidate` | 重跑 L4 归纳 |
| `memory_restrict` | `restrict` | 隐藏内容，**可撤销**，可带 TTL |
| `memory_forget` | `forget` | 擦除内容，墓碑**不可复活** |
| `memory_resurface` | `resurface` | 解除隐藏；救不回墓碑 |

`memory_restrict` 与 `memory_forget` 的区别写在工具描述里，因为 Agent 只看描述：
前者是关于"访问"的可逆决定，后者是关于"内容"的不可逆决定。

## 客户端配置（示例）

DSH 插件侧的 MCP 服务器条目：

```json
{
  "mcpServers": {
    "ams": {
      "command": "python",
      "args": ["-m", "ams.mcp_server", "--db", "D:/data/ams.sqlite3"],
      "env": {
        "PYTHONPATH": "D:/Coding/dsh-atom-memory/src",
        "PYTHONIOENCODING": "utf-8",
        "AMS_SIDE_LLM_ENDPOINT": "http://127.0.0.1:8081/v1",
        "AMS_SIDE_LLM_MODEL": "extract-model",
        "AMS_SESSION_LLM_ENDPOINT": "http://127.0.0.1:8080/v1"
      }
    }
  }
}
```

旁路 LLM 的两个变量只有 `memory_ingest(extract=true)` 需要，只读用法可以不设。
`AMS_SESSION_LLM_ENDPOINT` 用于 G2 隔离校验：端点与旁路相同即启动失败，不是警告。

## 三条必须知道的实现约定

1. **stdout 只走帧。** `serve()` 把整个会话期间的 `sys.stdout` 换到 stderr，日志显式写 stderr。
   包里任何一处 `print` 或库警告都只会污染日志，不会污染协议流——否则一帧被打断，客户端解析器就失步。
2. **写能力是独立的启动开关，不是参数。** `tools/list` 不列出写工具，`tools/call` 按名字直接拒绝。
   只过滤列表不拦调用不算防御：客户端不调 `tools/list` 直接按名调用是常见行为。
3. **工具失败是结果，不是异常。** 工具内部抛错返回 `isError: true` 的 result，让模型读到并换个做法；
   只有协议级错误（未知工具、参数不合法、帧损坏）才回 JSON-RPC error。`-32602` 与 `-32603` 的区别
   决定了客户端该不该重试。

## 参数校验

每个工具声明 `inputSchema`，`additionalProperties: false`。多给一个键就是拒绝，不是忽略：
`limt` 打成错字后被静默当成 `limit=10` 回答，是最难发现的失败。类型检查刻意严格——JSON `true`
传给 `integer` 参数会报错，而不是被 `int(True) == 1` 吞掉。

## 测试

```
$env:PYTHONPATH="src"; python -m pytest tests/test_mcp_server.py -q
```

55 个用例覆盖：握手与版本协商、通知不回复、坏帧后循环继续、批量帧保序、schema 与处理函数一致、
只读闸门（隐藏 + 按名拒绝）、每个工具的往返、hook 写入引用的文件真实存在且字符区间能引用原文、
轮次写入按 turn 幂等、进程上下文（工具输出/思考）按形状被拒、Agent 归因不并入用户断言、
墓碑不可复活，以及 `serve()` 的真实逐行传输。