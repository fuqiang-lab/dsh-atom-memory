# dsh-atom-memory

DeepSeek Harness 插件：以 [AMS](../../README.md) 为后端的长期记忆。完整的设计映射见
[`docs/DESIGN.md`](docs/DESIGN.md)，部署步骤见 [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)，
运维手册见 [`docs/OPERATIONS.md`](docs/OPERATIONS.md)。

## 目录

```
index.js                 Host 插件入口（工具、提示词、生命周期钩子、设置路由）
client.js                设置页「记忆」选项卡（Client 插件）
lib/                     配置、sidecar 客户端、运行时状态、规则、提示词、工具、设置 API
bridge/ams_bridge.py     AMS Python sidecar（stdio JSON-RPC）
bridge/providers.py      嵌入与旁路 LLM 适配
prompts/                 strategy_v1.md / dynamic_v1.md
rules.yaml               确定性规则示例
config.example.yaml      插件配置示例
tests/                   Node 单元/集成测试（含真实 sidecar）
docs/                    设计说明、部署、运维、插件详情页
```

## 开发

```powershell
node --test                              # 规则、配置、运行时、真实 sidecar、客户端与打包检查
python -W ignore -m pytest -q ..         # AMS 仓库测试（需要 AMS 源码）
```

sidecar 测试默认从 `../src` 找 AMS；也可设置 `AMS_LIB_PATH`，或
`DSH_ATOM_MEMORY_PYTHON` 指定 Python 可执行文件。

## 安装（概要）

仓库根的 `package.json` 是安装单元：它声明组合包、转发本目录的入口与语言资源，并把 AMS
源码放在同级 `src/`。所以在 DSH 的 Plugins → Add plugin 里选**仓库根**（或填 GitHub 地址
`https://github.com/fuqiang-lab/dsh-atom-memory`），插件和记忆系统会一起装好，sidecar 自动
使用包内 `src/`，无需 `pip install -e`；只装本目录时才需要 AMS 已可 `import` 或配置
`ams_lib_path`。运行期依赖（jieba / sqlite-vec / PyYAML / onnxruntime）由插件首次使用时
自动装进 `~/.dsh/atom-memory/pyenv`，**不需要手动 pip install**。安装后 `cordis.patch.yml` 会插入 `dsh-atom-memory` 行；把
`config.example.yaml` 中需要的字段合并到该行的 `config` 里。**需要新的会话**才能看到新注册
的工具。

## 许可证

与 AMS 仓库保持一致（实现仓库内未声明时按 MIT 处理）。
