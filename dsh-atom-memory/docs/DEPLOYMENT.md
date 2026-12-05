# 部署手册

目标读者：在本机把 `dsh-atom-memory` 装进 DSH profile 并确认它真的工作。

## 1. 前置条件

| 项 | 要求 | 检查 |
| :--- | :--- | :--- |
| Python | ≥ 3.11 | `python --version` |
| Python 依赖 | `jieba`、`sqlite-vec`、`PyYAML` | `python -c "import jieba, sqlite_vec, yaml"` |
| AMS 库 | 可 `import ams`，或用 `ams_lib_path` 指向其 `src` | `python -c "import ams; print(ams.__file__)"` |
| DSH | 支持 bundle 插件与 `ctx.connection` 的版本（本仓库对 0.2.2-rc.5 验证） | Plugins 页面可添加本地目录 |

安装 AMS（在本仓库根目录）：

```powershell
pip install -e D:\Coding\dsh-atom-memory
```

如果不想安装进 site-packages，保持源码布局并在插件配置里设置：

```yaml
ams_lib_path: D:\Coding\dsh-atom-memory\src
```

## 2. 选择 Provider

插件开箱可用，但默认是**离线降级模式**：

- 嵌入：`HashEmbeddings`（字符 bigram 特征哈希，无网络、确定性；语义检索弱）；
- 旁路 LLM：`HeuristicSideLLM`（按行抽取用户事实，不抽实体、不生成教训）。

生产建议配置 OpenAI 兼容端点（两者都可以指向任意兼容服务，例如本地 vLLM/Ollama 网关）：

```yaml
ams_embedding_endpoint: https://api.openai.com/v1
ams_embedding_model: text-embedding-3-small
ams_embedding_dim: 1024
ams_embedding_api_key: sk-...

ams_side_llm_endpoint: https://api.openai.com/v1
ams_side_llm_model: gpt-4o-mini
ams_side_llm_api_key: sk-...
```

> 硬约束（AMS §9.1.3）：旁路 LLM 端点不得与 DSH 会话 LLM 端点相同。插件不读取 DSH 的
> 模型凭据，也不把会话 LLM 传给 AMS。

## 3. 安装插件

### 3.1 通过界面

DSH → **Plugins** → **Add plugin** → 选择本目录
`D:\Coding\dsh-atom-memory\dsh-atom-memory`。

### 3.2 通过 `plugin_manager`

在 DSH 会话里使用 `plugin_manager`：

```
action: install_bundle
target: D:\Coding\dsh-atom-memory\dsh-atom-memory
```

安装会写入 profile 的 `package.json` 与 `cordis.patch.yml`，并插入
`id: dsh-atom-memory` 的行。**替换已安装的同名包需要重启 DSH**；首次安装通常可直接生效，
但新工具只对**新会话**可见。

## 4. 配置

安装后编辑 profile 的 patch 层（`$DSH_PROFILE_DIR/cordis.patch.yml`），在该行下补充配置。
最小可用配置：

```yaml
- id: dsh-atom-memory
  name: dsh-atom-memory
  config:
    ams_endpoint: sidecar
    ams_python: python
    ams_lib_path: D:\Coding\dsh-atom-memory\src
    ams_db_path: C:\Users\<you>\.dsh\atom-memory\ams.sqlite3
    tenant_id: dsh
    user_id: local
```

字段全集见 `config.example.yaml`；常用项：

| 字段 | 默认 | 说明 |
| :--- | :--- | :--- |
| `first_turn_preinject` | `true` | 首轮是否自动检索 |
| `search_timeout_seconds` | `3` | 单次检索超时（超时用上次结果） |
| `search_max_per_session` | `10` | 每会话工具检索上限 |
| `deterministic_rules_path` | `./rules.yaml` | 规则文件，相对路径按插件目录解析 |
| `prompt_version` | `v1` | 选择 `prompts/*_v1.md` |
| `enable_task_end_hook` | `false` | DSH 无 TaskContext；开启为回合级推导 |

## 5. 验证

1. **插件行**：Plugins 页面出现 **Atom Memory**，标题/说明/图标正常，无元数据诊断。
2. **新会话**：新建会话，问一句会触发记忆的问题，例如"你还记得我的偏好吗？"。
   预期模型能看到 `memory_search` 工具；若已预注入，system prompt 中出现
   `## 当前会话已预注入的记忆`。
3. **设置页**：Settings → **记忆**（首次安装后如未出现，刷新页面）。
   - 顶部显示 scope（`dsh/local`）；
   - 后端可用时无警告条；画像保存后提示"数秒内生效"；
   - 记忆管理列表能刷新出刚写入的内容；
   - 图谱在无实体时显示空状态（离线降级模式下实体抽取被跳过，属预期）。
   - 导入大文件时注意：设置页走 DSH 的 `/api` 桥，实际请求体上限约 300 MiB，配置里的
     `import_max_file_size_mb` 更大也会先被宿主拒绝；超大快照请直接用 AMS API 导入。
4. **健康检查**：设置页加载即调用 `/api/atom-memory?action=health`；也可在浏览器
   DevTools 的 Network 面板确认返回 `backend.available: true` 与 providers 降级标记。
5. **日志**：Host 日志中以 `atom-memory:` 开头，出现 `AMS backend ready`、
   `pre-injected N memory item(s)` 即为正常。

## 6. 常见故障

| 现象 | 原因 | 处理 |
| :--- | :--- | :--- |
| 工具不出现 | 插件行未激活 / 旧会话 | 新开会话；检查 Plugins 行状态与配置错误 |
| `spawn python ENOENT` | PATH 里没有 Python | 设 `ams_python` 为绝对路径（如 `C:\Program Files\Python314\python.exe`） |
| `backend_unavailable` + `ModuleNotFoundError: ams` | AMS 未安装 | `pip install -e` 或设 `ams_lib_path` |
| `No module named jieba` / `sqlite_vec` | 依赖缺失 | `pip install jieba sqlite-vec PyYAML` |
| 设置页 404 | 插件行未激活 / 路由未注册 | 检查 `settings_tab_enabled`，重启后新会话 |
| `embedding dimension mismatch` | 数据库由另一维度建立 | 使用相同 `ams_embedding_dim`，或换新 `ams_db_path` |
| 首轮检索慢 | Python 冷启动 | 首次可容忍；插件激活时会后台预启动 sidecar，之后变快 |
| 设置页"后端不可用" | sidecar 启动失败 | 看 Host 日志 `atom-memory: backend unavailable at startup` 与侧车 stderr |
| 写入后立刻搜不到 | 异步写入 | 等数秒或等 Host 周期 drain；这是设计语义，不是 bug |

## 7. 升级与卸载

- **升级**：替换本目录内容后，在 Plugins 中重装/更新；**必须重启**才能加载新的 Host
  JavaScript。配置在 profile patch 层，不随包升级丢失。
- **卸载**：Plugins → 移除 **Atom Memory**。记忆数据仍在 `ams_db_path` 指向的 SQLite
  文件中，不会被删除；需要清理时先导出快照，再手动删除该文件。
