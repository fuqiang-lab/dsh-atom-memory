# 部署手册

目标读者：在本机把 `dsh-atom-memory` 装进 DSH profile 并确认它真的工作。

## 1. 前置条件

| 项 | 要求 | 检查 |
| :--- | :--- | :--- |
| Python | ≥ 3.11 | `python --version` |
| Python 依赖 | `jieba`、`sqlite-vec`、`PyYAML` | `python -c "import jieba, sqlite_vec, yaml"` |
| AMS 库 | 仓库根安装时随包自带 `src/`，无需单独安装；只装插件子目录时才需要 `pip install -e` 或 `ams_lib_path` | `python -c "import ams; print(ams.__file__)"` |
| DSH | 支持 bundle 插件与 `ctx.connection` 的版本（本仓库对 0.2.2-rc.5 验证） | Plugins 页面可添加本地目录 |

安装 AMS（仅当安装的是插件子目录 `dsh-atom-memory/` 时才需要；安装仓库根时 AMS 源码随包自带，见 §3）：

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
- 抽取模型：留空时用 **DSH 当前默认模型**（Host 侧调用 `ctx.llm`，再把成品事实交给
  AMS）。若 DSH 默认模型也不可用，才降级为 `HeuristicSideLLM`（按行抽取用户事实，不抽
  实体、不生成教训）——这一档会把"提交并推送"这类指令也记成记忆，属降级而非正常状态。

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

> 端点隔离不再是硬校验：`side_llm_endpoint` 可以与 DSH 会话模型指向同一端点（AMS 只在
> `session_llm_endpoint` 非空时校验查询侧模型）。默认路径根本不需要端点——插件直接把
> DSH 默认模型当作抽取模型，也不读取 DSH 的凭据。

以上两项也可以不改配置，直接在 **Settings → 记忆 → 记忆后端** 里填写：页面写入
`~/.dsh/atom-memory/backend.json`，保存后自动重启 sidecar 生效，优先级高于插件行。

### 2.1 不配端点：用内置本地向量模型

`ams_embedding_endpoint` 留空时，sidecar 会尝试用**本地 ONNX 模型**（默认
`bge-small-zh-v1.5`，512 维、MIT 许可），而不是直接退回哈希向量：

```yaml
ams_local_embedding_mode: auto       # auto | off | required
ams_local_embedding_model: bge-small-zh-v1.5
ams_local_embedding_dir: ""          # 留空 = ~/.dsh/atom-memory/models
ams_local_embedding_download: true
```

- **推理依赖自动安装**：`onnxruntime` 由插件自己装（见 §2.2），用户不需要 `pip install`。
  它确实装不上时（平台没有 wheel）`providers.embedding` 回落 `hash`，
  `providers.embedding_detail` 写明原因，健康面板与设置页都会显示，不是静默降级。
- **权重**：约 24 MB（int8 `onnx/model_quantized.onnx` + `vocab.txt`），来自
  `Xenova/bge-small-zh-v1.5`（`BAAI/bge-small-zh-v1.5` 只发布 PyTorch 权重，没有 ONNX）。
  首次在设置页点「下载模型」才下载，或把两个文件放进 `<dir>/bge-small-zh-v1.5/`
  （离线/内网安装就这么做）。
- **摘要**：清单钉了官方 `sha256` 与字节数，落盘前逐字节校验；下载到网页/错误页会在
  写盘前被拒（不是 TOFU 直接收下）。
- **下载源**：`ams_local_embedding_source` 默认 `auto`，按 `bridge/local_models.json`
  的顺序尝试——先 `hf-mirror`（国内可用的 HF 镜像），再 `huggingface`。`auto` 不看
  自定义链接（否则填错又忘清空的链接会一直在最前面）；要用自己的镜像就把下载源选成
  `custom`。也可以给命名的源换目录：

  ```yaml
  ams_local_embedding_source: hf-mirror     # auto | hf-mirror | huggingface | custom
  ams_local_embedding_source_url: ""        # custom 时必填；也可给已命名源换代理
  ```

  自定义链接要填**目录**（末尾保留 `/`），下载时拼成 `{链接}{仓库内路径}`，例如
  `https://hf-mirror.com/Xenova/bge-small-zh-v1.5/resolve/main/`。链接必须到
  `…/resolve/<分支>/` 这一级：直接填仓库网页地址会拿到 200 + HTML，现在会被拒收并
  在错误里说明。设置页「下载源」下拉可选，状态行显示候选地址与上次成功用的源。
- **校验**：`bridge/local_models.json` 里登记了 `sha256` 就强校验；留空时把首次下载
  到的摘要记进 `<dir>/<model>/manifest.json`（TOFU），之后每次启动都按它校验。想固定
  供应链，把 manifest 里的摘要回填到 `local_models.json`。
- **维度不用改**：模型输出按 `ams_embedding_dim` 补零对齐（余弦与 L2 距离不变），所以
  默认的 1024 维数据库可以继续用；设成 512 则省一半向量存储。
- **切换要重算**：换模型或改维度后，到 设置 → 记忆 → 记忆后端 点「重算全部向量」
  （AMS `reembed_all`），否则旧向量与新模型不可比。

### 2.2 依赖自动安装（不需要手动 pip install）

插件背后是 Python sidecar，它需要 jieba / sqlite-vec / PyYAML，本地向量模型还需要
onnxruntime。这三步由插件自己做（`lib/deps.js`）：

1. 用配置的解释器（`ams_python`）探一次 `import`，缺什么一目了然；
2. 缺依赖时在**插件自管的 venv**（`ams_python_venv`，默认 `~/.dsh/atom-memory/pyenv`）
   里按 `bridge/requirements.txt` 安装；`python -m venv` 不可用时退回
   `python -m pip install --user`，两条路都不改用户已有环境；
3. `onnxruntime` 走 `bridge/requirements-local.txt` 单独装，**失败只警告**：它缺失只影响
   「内置本地模型」，不影响记忆后端本身。

```yaml
ams_python_venv: "~/.dsh/atom-memory/pyenv"   # 留空 = 只用系统解释器
ams_auto_install_deps: true                  # false = 只探测，用设置页按钮安装
```

设置页 → 记忆 → 记忆后端 → 「Python 运行环境」显示当前解释器、缺什么，以及
「检查并安装依赖」按钮（装完自动重启 sidecar）。首次安装需要联网一次，之后离线可用；
内网/无网络环境可以把 `ams_auto_install_deps` 关掉，先在有网机器上装好并复制整个
`ams_python_venv` 目录（或直接用端点配置向量模型，见 §2）。

## 3. 安装插件

仓库根的 [`package.json`](../../package.json) 本身就是组合包：它声明 `dsh.bundle.patch`、把插件入口与语言资源转发到 `dsh-atom-memory/`，并把 AMS 源码放进 `src/`。因此安装仓库根会**连同记忆系统一起安装**，sidecar 会自动使用包内的 `src/`（无需 `pip install -e`）。

### 3.1 通过 GitHub 仓库（推荐）

DSH → **Plugins** → **Add plugin**，填入：

```
https://github.com/fuqiang-lab/dsh-atom-memory
```

或 `github:fuqiang-lab/dsh-atom-memory`。安装后的包在 profile 的 `node_modules/dsh-atom-memory`，其中 `dsh-atom-memory/` 是插件、`src/ams/` 是记忆系统。

### 3.2 通过界面装本地目录

DSH → **Plugins** → **Add plugin** → 选择本目录 `D:\Coding\dsh-atom-memory`（同样是仓库根）。

只装 `D:\Coding\dsh-atom-memory\dsh-atom-memory` 也能用，但那份清单不带 `src/`，需要按 §1 执行 `pip install -e`，或在该行配置 `ams_lib_path`。

### 3.3 通过 `plugin_manager`

在 DSH 会话里使用 `plugin_manager`：

```
action: install_bundle
target: D:\Coding\dsh-atom-memory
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

从仓库根安装时 `ams_lib_path` 可以整行省略：插件会优先使用与自身同级的 `src/`，只有显式配置时才覆盖。

字段全集见 `config.example.yaml`；常用项：

| 字段 | 默认 | 说明 |
| :--- | :--- | :--- |
| `first_turn_preinject` | `true` | 首轮是否自动检索 |
| `search_timeout_seconds` | `3` | 单次检索超时（超时用上次结果） |
| `search_max_per_session` | `10` | 每会话工具检索上限 |
| `deterministic_rules_path` | `./rules.yaml` | 规则文件，相对路径按插件目录解析 |
| `prompt_version` | `v1` | 选择 `prompts/*_v1.md` |
| `enable_task_end_hook` | `false` | DSH 无 TaskContext；开启为回合级推导 |
| `ams_backend_settings_path` | `~/.dsh/atom-memory/backend.json` | 设置页「记忆后端」的持久化文件 |

## 5. 验证

1. **插件行**：Plugins 页面出现 **Atom Memory**，标题/说明/图标正常，无元数据诊断。
2. **新会话**：新建会话，问一句会触发记忆的问题，例如"你还记得我的偏好吗？"。
   预期模型能看到 `memory_search` 工具；若已预注入，system prompt 中出现
   `## 当前会话已预注入的记忆`。
3. **设置页**：Settings → **记忆**（首次安装后如未出现，刷新页面）。
   - 顶部显示 scope（`dsh/local`）；
   - **记忆后端**页顶部一行写清当前抽取方式：`DSH 默认模型 <provider>/<model>`、
     `使用自定义端点 <url>` 或 `本地启发式抽取`（后者说明质量最低）；
   - 后端可用时无警告条；画像保存后提示"数秒内生效"；
   - 记忆管理列表能刷新出刚写入的内容；
   - 图谱在无实体时显示空状态（离线降级模式下实体抽取被跳过，属预期）。
   - 导入大文件时注意：设置页走 DSH 的 `/api` 桥，实际请求体上限约 300 MiB，配置里的
     `import_max_file_size_mb` 更大也会先被宿主拒绝；超大快照请直接用 AMS API 导入。
4. **健康检查**：设置页加载即调用 `/api/atom-memory?action=health`；也可在浏览器
   DevTools 的 Network 面板确认返回 `backend.available: true` 与 providers 降级标记。
5. **日志**：Host 日志中以 `atom-memory:` 开头，出现 `AMS backend ready`、
   `pre-injected N memory item(s)` 即为正常。
6. **依赖自检**：缺少 `jieba` / `sqlite-vec` / `PyYAML` 时，插件启动即检测，并在输入框上方
   与 Settings → 记忆显示缺哪些包、可直接粘贴的安装命令（按当前 `ams_python` 生成）；补装后
   重启 DSH 即恢复，不需要重装插件。

## 6. 常见故障

| 现象 | 原因 | 处理 |
| :--- | :--- | :--- |
| 工具不出现 | 插件行未激活 / 旧会话 | 新开会话；检查 Plugins 行状态与配置错误 |
| `spawn python ENOENT` | PATH 里没有 Python | 设 `ams_python` 为绝对路径（如 `C:\Program Files\Python314\python.exe`） |
| `backend_unavailable` + `ModuleNotFoundError: ams` | AMS 不可导入 | 仓库根安装应自带 `src/`，先确认包内该目录存在；插件子目录安装则 `pip install -e` 或设 `ams_lib_path` |
| `No module named jieba` / `sqlite_vec` / `yaml` | 本机 Python 缺少运行时依赖 | 插件启动时会自检并在设置页与输入框上方提示缺哪些包及安装命令；照提示运行 `<python> -m pip install jieba sqlite-vec PyYAML` 后重启 DSH |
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
