/**
 * Memory runtime: per-session state, buffering, query cache, call caps,
 * degradation and retries (design §4, §5, §7).
 *
 * Everything here is a derived cache. The session log and AMS own the durable
 * state; losing a buffer is an accepted risk (§10 #5), losing a session must
 * never be.
 */

import {
  backendPluginOverrides,
  loadBackendSettings,
  maskBackendSettings,
  saveBackendSettings,
} from './backend-settings.js';
import { join } from 'node:path';

import { BridgeError } from './bridge.js';
import { ensurePythonEnvironment } from './deps.js';
import { conversationOf } from './dsh-model.js';
import { normalizeConfig } from './config.js';

const SEARCH_LIMIT_ERROR = {
  error: 'search_limit_reached',
  hint: '使用最近的检索结果；本次会话的 memory_search 调用次数已用完',
};

export class SessionState {
  constructor(agentId) {
    this.agentId = agentId;
    this.startedAt = Date.now();
    this.lastActivityAt = Date.now();
    this.turn = 0;
    this.step = 0;

    this.preinjected = false;
    this.preinjectedBlock = '';
    this.injected = [];
    this.injectedIds = new Set();

    this.searchCount = 0;
    this.cache = new Map();
    this.lastSearch = null;

    this.pendingWrites = new Map();
    this.buffer = [];
    this.bufferTurns = 0;
    this.seenMessageIds = new Set();
    this.trace = [];
    this.statusLines = [];
    this.degraded = [];
    this.backendDown = false;
  }
}

function clip(text, limit) {
  const value = String(text ?? '').replace(/\s+/g, ' ').trim();
  return value.length > limit ? `${value.slice(0, limit)}…` : value;
}

/** Extract plain text from a DSH message regardless of content-block shape. */
export function messageText(message) {
  if (!message) return '';
  if (typeof message === 'string') return message;
  const content = message.content ?? message.parts ?? message.text;
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map(block => {
        if (typeof block === 'string') return block;
        if (block?.type === 'text' && typeof block.text === 'string') return block.text;
        if (typeof block?.text === 'string') return block.text;
        return '';
      })
      .filter(Boolean)
      .join('\n');
  }
  return '';
}

function normalizeQuery(query) {
  return String(query ?? '')
    .toLocaleLowerCase()
    .replace(/\s+/g, ' ')
    .trim();
}

/** Quote one command argument so the hint can be pasted into a terminal. */
function commandArgument(value) {
  const text = String(value ?? '');
  return /[\s"]/u.test(text) ? `"${text}"` : text;
}

/**
 * Turn a sidecar failure into the user-actionable problem the settings page and
 * the composer notice render, or null for failures without a known remedy.
 * @param {unknown} error
 * @param {{ amsPython?: string } | undefined} config
 */
/**
 * Pick the download-source fields out of a page payload.
 * The settings page sends the draft source/URL so "下载模型" works before saving,
 * and unsaved fields fall through to whatever `configure` already has.
 * @param {Record<string, unknown>} input
 * @returns {{source?: string, source_url?: string}}
 */
export function localModelParams(input) {
  const params = {};
  const source = String(input?.source ?? '').trim();
  const sourceUrl = String(input?.source_url ?? '').trim();
  if (source) params.source = source;
  if (sourceUrl) params.source_url = sourceUrl;
  return params;
}

export function describeBackendProblem(error, config) {
  if (error?.code !== 'missing_python_dependencies') return null;
  const details = error.details ?? {};
  const modules = Array.isArray(details.missing) ? details.missing.map(String) : [];
  const packages = Array.isArray(details.packages) ? details.packages.map(String) : [];
  if (packages.length === 0) return null;
  const python = String(config?.amsPython ?? '').trim() || 'python';
  return Object.freeze({
    code: 'missing_python_dependencies',
    modules,
    packages,
    python,
    command: `${commandArgument(python)} -m pip install ${packages.join(' ')}`,
  });
}

export class MemoryRuntime {
  constructor({ config, bridge, rules, prompts, logger, extractor, rawConfig }) {
    this.config = config;
    this.bridge = bridge;
    this.rules = rules;
    this.prompts = prompts;
    this.logger = logger;
    /** DSH-model extractor; absent when `ctx.llm` never became available. */
    this.extractor = extractor ?? null;
    /** Plugin row config, kept so the settings page can show the defaults. */
    this.rawConfig = rawConfig ?? {};
    /** @type {Map<string, SessionState>} */
    this.sessions = new Map();
    this.retryQueue = [];
    this.timer = null;
    this.ticking = false;
    this.backendError = null;
    /** @type {null | ReturnType<typeof describeBackendProblem>} */
    this.backendProblem = null;
    this.lastDrainAt = 0;
    this.closed = false;
    /** @type {null | object} dependency bootstrap result */
    this.pythonStatus = null;
    this.pythonPromise = null;
    /** @type {Error | null} last bootstrap failure, surfaced by the settings page */
    this.pythonError = null;
  }

  // -- backend ------------------------------------------------------------

  get scope() {
    return {
      tenant_id: this.config.tenantId,
      user_id: this.config.userId,
      project_id: null,
    };
  }

  bridgeSettings() {
    return {
      ams_lib_path: this.config.amsLibPath,
      ams_config_path: this.config.amsConfigPath,
      ams_db_path: this.config.amsDbPath,
      embedding: {
        endpoint: this.config.embedding.endpoint,
        model: this.config.embedding.model,
        dim: this.config.embedding.dim,
        api_key: this.config.embedding.apiKey,
      },
      local_embedding: {
        mode: this.config.localEmbedding.mode,
        model: this.config.localEmbedding.model,
        dir: this.config.localEmbedding.dir,
        allow_download: this.config.localEmbedding.allowDownload,
        // 下载源：auto 会按清单顺序回退（HF → 魔搭），国内网络通常只用魔搭就够。
        source: this.config.localEmbedding.source,
        source_url: this.config.localEmbedding.sourceUrl,
        // 首次启动就把权重拉下来，免得用户以后第一次写入才等下载。
        prefetch: this.config.modelPrefetch,
      },
      side_llm: {
        endpoint: this.config.sideLlm.endpoint,
        model: this.config.sideLlm.model,
        api_key: this.config.sideLlm.apiKey,
        // No endpoint: the Host extracts with the DSH model, and the sidecar
        // only keeps the local fallback for entity/lesson extraction.
        host: !this.config.sideLlm.endpoint,
      },
      fallback_mode: this.config.fallbackMode,
      tenant_id: this.config.tenantId,
      user_id: this.config.userId,
    };
  }

  /**
   * Options for the dependency bootstrap (shared by the lazy path and the button).
   * @param {boolean} autoInstall
   */
  pythonOptions(autoInstall) {
    return {
      python: this.config.amsPython,
      venvDir: this.config.pythonVenv,
      autoInstall,
      bridgeDir: join(this.config.packageDir, 'bridge'),
      logger: this.logger,
    };
  }

  /**
   * Resolve the interpreter the sidecar runs on, installing dependencies into the
   * plugin's own venv when they are missing.
   *
   * `ams_auto_install_deps=false` keeps the old behaviour: probe only, and let the
   * settings page report what is missing.
   * @returns {Promise<object>} dependency status
   */
  async ensurePython() {
    if (this.pythonPromise) return this.pythonPromise;
    this.bridge.setStartTimeoutMs?.(
      this.config.modelPrefetch
        ? Math.max(this.config.bridgeStartTimeoutMs, 900000)
        : this.config.bridgeStartTimeoutMs,
    );
    this.pythonPromise = ensurePythonEnvironment(this.pythonOptions(this.config.autoInstallDeps))
      .then(status => {
        this.pythonStatus = status;
        this.pythonError = null;
        this.bridge.setPython?.(status.python);
        if (status.installed.length) {
          this.logger.info?.(`atom-memory: python environment ready (${status.mode}: ${status.python})`);
        }
        if (!status.ok) {
          this.logger.warn?.(`atom-memory: ${status.detail || 'python dependencies are incomplete'}`);
        }
        return status;
      })
      .catch(error => {
        // 引导失败不阻塞后端：sidecar 自己报出的 `missing_python_dependencies` 里带着
        // 可执行的 pip 命令，比这里抛更具体；安装细节留给设置页的「安装依赖」。
        this.pythonError = error;
        this.pythonPromise = null;
        this.logger.warn?.(`atom-memory: python dependency bootstrap failed: ${error.message}`);
        return null;
      });
    return this.pythonPromise;
  }

  /** Dependency status for the settings page: probe only, never install. */
  async depsStatus() {
    const status = this.pythonStatus ?? (await ensurePythonEnvironment(this.pythonOptions(false)));
    return { ...status, error: this.pythonError?.message ?? '' };
  }

  /** 显式安装/修复依赖，然后重启 sidecar 让它用上新环境。 */
  async installDeps() {
    this.pythonPromise = null;
    this.pythonStatus = null;
    const status = await ensurePythonEnvironment(this.pythonOptions(true));
    this.pythonStatus = status;
    this.pythonError = null;
    this.bridge.setPython?.(status.python);
    this.logger.info?.(`atom-memory: python environment ready (${status.mode}: ${status.python})`);
    try {
      await this.bridge.restart(this.bridgeSettings());
    } catch (error) {
      this.logger.warn?.(`atom-memory: sidecar restart after dependency install failed: ${error.message}`);
    }
    return status;
  }

  async ensureBackend() {
    if (this.bridge.available) return this.bridge.health;
    await this.ensurePython();
    try {
      const health = await this.bridge.configure(this.bridgeSettings());
      this.backendError = health?.available === false ? health.detail : null;
      this.backendProblem = null;
      return health;
    } catch (error) {
      this.backendError = error.message;
      this.backendProblem = describeBackendProblem(error, this.config);
      throw error;
    }
  }

  /**
   * One sentence naming what the backend lacks and the command that fixes it.
   * Empty when the last failure has no known remedy.
   */
  problemDetail() {
    const problem = this.backendProblem;
    if (!problem) return '';
    return `缺少 Python 依赖 ${problem.packages.join('、')}；运行 ${problem.command} 后重启 DSH`;
  }

  async health() {
    try {
      await this.ensureBackend();
      const health = await this.bridge.call('health', {}, 5000);
      return { available: health?.available !== false, detail: this.backendError ?? '', problem: this.backendProblem, health };
    } catch (error) {
      return { available: false, detail: `${error.code ?? 'error'}: ${error.message}`, problem: this.backendProblem };
    }
  }

  // -- extraction strategy + backend settings (§13 「记忆后端」) ----------

  /**
   * Which model extracts facts right now.
   * `endpoint` = AMS calls the configured side LLM over HTTP; `dsh` = the Host
   * extracts with the DSH model; `heuristic` = offline line splitter (degraded).
   */
  get extractionMode() {
    if (this.config.sideLlm.endpoint) return 'endpoint';
    if (this.extractor?.available?.()) return 'dsh';
    return 'heuristic';
  }

  /** The DSH model that would extract, for display; null when none resolves. */
  dshModel() {
    return this.extractor?.describe?.() ?? null;
  }

  /**
   * Backend settings as the settings page renders them.
   * Secrets are reduced to `*_set` flags; plugin-row values ride separately so
   * the page can show what "清除" would fall back to.
   * @returns {Promise<object>}
   */
  async backendView() {
    const saved = await loadBackendSettings(this.config.backendSettingsPath);
    const row = this.rawConfig ?? {};
    return {
      mode: this.extractionMode,
      side_llm: {
        endpoint: this.config.sideLlm.endpoint,
        model: this.config.sideLlm.model,
        api_key_set: Boolean(this.config.sideLlm.apiKey),
      },
      embedding: {
        endpoint: this.config.embedding.endpoint,
        model: this.config.embedding.model,
        dim: this.config.embedding.dim,
        api_key_set: Boolean(this.config.embedding.apiKey),
      },
      local_embedding: {
        mode: this.config.localEmbedding.mode,
        model: this.config.localEmbedding.model,
        dir: this.config.localEmbedding.dir,
        // 健康检查里由 sidecar 报回：用的是哪个实现、为什么降级。
        active: this.bridge.health?.providers?.embedding ?? null,
        detail: this.bridge.health?.providers?.embedding_detail ?? '',
      },
      saved: maskBackendSettings(saved),
      plugin_config: {
        side_llm_endpoint: String(row.ams_side_llm_endpoint ?? ''),
        side_llm_model: String(row.ams_side_llm_model ?? ''),
        embedding_endpoint: String(row.ams_embedding_endpoint ?? ''),
        embedding_model: String(row.ams_embedding_model ?? ''),
        embedding_dim: Number(row.ams_embedding_dim ?? this.config.embedding.dim),
      },
      dsh_model: this.dshModel(),
      dsh_available: Boolean(this.extractor?.available?.()),
    };
  }

  /**
   * Persist a settings patch and bring the sidecar back up with it.
   * A failure to restart is reported through the normal backend degradation
   * path: the settings still land on disk for the next start.
   * @param {Record<string, unknown>} patch
   * @returns {Promise<object>} the refreshed view
   */
  async applyBackendSettings(patch) {
    const saved = await saveBackendSettings(this.config.backendSettingsPath, patch);
    const next = normalizeConfig(
      { ...this.rawConfig, ...backendPluginOverrides(saved) },
      { packageDir: this.config.packageDir },
    );
    this.config = next;
    this.backendError = null;
    this.backendProblem = null;
    this.logger.info?.(`atom-memory: backend settings saved (extraction=${this.extractionMode})`);
    try {
      await this.bridge.restart(this.bridgeSettings());
    } catch (error) {
      this.backendError = error.message;
      this.backendProblem = describeBackendProblem(error, next);
      this.logger.warn?.(`atom-memory: backend restart failed after a settings change: ${error.message}`);
    }
    return this.backendView();
  }

  /** 本地向量模型的安装状态（设置页显示"已安装 / 缺少哪些文件"）。 */
  async localModelStatus(overrides = {}) {
    return this.bridge.call('local_model_status', localModelParams(overrides), 20000);
  }

  /**
   * 下载并校验本地模型权重。
   *
   * 下载是页面上的显式动作，不是 `configure` 的副作用：权重 ~100 MB，写入链路
   * 不该被它拖住；内网/离线场景把文件放进 `localEmbedding.dir` 即可，不需要联网。
   */
  async downloadLocalModel(overrides = {}) {
    return this.bridge.call('local_model_download', localModelParams(overrides), 900000);
  }

  /**
   * 换向量模型或改维度后的全库重算（AMS `reembed_all`）。
   * 旧模型产出的向量与新模型不可比，没有这一步就会检索出一堆无关记忆。
   */
  async reembedAll() {
    await this.ensureBackend();
    return this.bridge.call('reembed_all', {}, Math.max(this.config.bridgeRequestTimeoutMs, 900000));
  }

  // -- sessions -----------------------------------------------------------

  stateFor(agent, { create = false } = {}) {
    if (!agent) return null;
    const id = typeof agent === 'string' ? agent : agent.id;
    if (!id) return null;
    let state = this.sessions.get(id);
    if (!state && create) {
      state = new SessionState(id);
      this.sessions.set(id, state);
      this.ensureTicker();
    }
    return state ?? null;
  }

  ensureTicker() {
    if (this.timer || this.closed) return;
    this.timer = setInterval(() => {
      void this.tick();
    }, this.config.bridgeDrainIntervalMs);
    this.timer.unref?.();
  }

  stopTickerIfIdle() {
    if (this.sessions.size > 0 || !this.timer) return;
    clearInterval(this.timer);
    this.timer = null;
  }

  // -- prompt contributions ----------------------------------------------

  dynamicSection(scope) {
    if (!this.config.promptFragmentsEnabled) return '';
    const state = this.stateFor(scope);
    if (!state || !state.preinjectedBlock) return '';
    return this.prompts.renderDynamic(state.preinjectedBlock);
  }

  stateContext(scope) {
    if (!this.config.promptFragmentsEnabled) return '';
    const state = this.stateFor(scope);
    if (!state) return '';
    const lines = state.statusLines.slice(-3).map(item => item.text);
    const mentionsPending = lines.some(line => line.includes('写入'));
    if (state.pendingWrites.size > 0 && !mentionsPending) {
      lines.push(`本次会话有 ${state.pendingWrites.size} 条写入已入队，尚未在检索中确认。`);
    }
    if (!lines.length) return '';
    return `## 记忆状态\n${lines.map(line => `- ${line}`).join('\n')}`;
  }

  // -- reads --------------------------------------------------------------

  async preinject(state, text) {
    if (state.preinjected) return;
    state.preinjected = true;
    if (!this.config.firstTurnPreinject || !text?.trim()) return;
    const query = clip(text, 400);
    const timeoutMs = Math.round(this.config.searchTimeoutSeconds * 1000);
    try {
      await this.ensureBackend();
      const result = await this.bridge.call(
        'search',
        {
          query,
          scope: this.scope,
          max_results: this.config.preinjectMaxResults,
        },
        timeoutMs,
      );
      const memories = Array.isArray(result?.memories) ? result.memories : [];
      state.injected = memories.map(item => ({
        id: item.id,
        data: item.data,
        type: item.type,
      }));
      for (const memory of state.injected) state.injectedIds.add(memory.id);
      state.preinjectedBlock = memories
        .map(memory => `- [${memory.id}] ${clip(memory.data, 120)}`)
        .join('\n');
      if (Array.isArray(result?.degraded) && result.degraded.length > 0) {
        this.status(state, `本次检索部分路径降级：${result.degraded.join(', ')}；结果可能不完整。`);
        state.degraded = result.degraded;
      }
      if (memories.length > 0) {
        this.logger.info?.(`atom-memory: pre-injected ${memories.length} memory item(s)`);
      }
    } catch (error) {
      this.logger.warn?.(`atom-memory: pre-injection degraded: ${error.message}`);
      const problem = this.problemDetail();
      this.status(
        state,
        problem
          ? `记忆检索暂不可用：${problem}。本次会话将不带预注入记忆继续。`
          : '记忆检索暂不可用，本次会话将不带预注入记忆继续。',
      );
    }
  }

  async search(state, query, maxResults) {
    if (!state) return { error: 'no_session', hint: '当前调用不在会话上下文中' };
    if (state.searchCount >= this.config.searchMaxPerSession) return SEARCH_LIMIT_ERROR;
    const key = normalizeQuery(query);
    const cached = state.cache.get(key);
    if (cached && Date.now() - cached.at <= this.config.searchCacheTtlSeconds * 1000) {
      return { ...cached.value, cached: true };
    }
    const timeoutMs = Math.round(this.config.searchTimeoutSeconds * 1000);
    let result;
    try {
      await this.ensureBackend();
      result = await this.bridge.call(
        'search',
        { query, scope: this.scope, max_results: maxResults },
        timeoutMs,
      );
      state.searchCount += 1;
    } catch (error) {
      state.searchCount += 1;
      if (error.code === 'timeout' && state.lastSearch) {
        return {
          ...state.lastSearch,
          cached: false,
          stale: true,
          degraded: [...new Set([...(state.lastSearch.degraded ?? []), 'timeout'])],
        };
      }
      this.status(state, '记忆检索失败，本次继续无记忆对话。');
      return {
        error: error.code === 'timeout' ? 'search_timeout' : 'storage_unavailable',
        hint: '记忆暂不可用，请继续当前对话',
      };
    }
    const memories = (result?.memories ?? []).map(memory => ({
      ...memory,
      already_injected: state.injectedIds.has(memory.id),
    }));
    const value = {
      memories,
      degraded: result?.degraded ?? [],
      cached: false,
    };
    state.cache.set(key, { at: Date.now(), value });
    state.lastSearch = value;
    this.reconcilePending(state, memories);
    if (value.degraded.length > 0) {
      this.status(state, `本次检索部分路径降级：${value.degraded.join(', ')}；结果可能不完整。`);
      state.degraded = value.degraded;
    }
    return value;
  }

  reconcilePending(state, memories) {
    if (state.pendingWrites.size === 0) return;
    const byText = new Map();
    for (const memory of memories) {
      byText.set(normalizeQuery(memory.data), memory);
    }
    for (const [jobId, write] of state.pendingWrites) {
      if (write.texts.some(text => byText.has(normalizeQuery(text)))) {
        state.pendingWrites.delete(jobId);
      }
    }
  }

  // -- writes -------------------------------------------------------------

  status(state, text) {
    if (!state) return;
    state.statusLines.push({ at: Date.now(), text });
    if (state.statusLines.length > 5) state.statusLines.shift();
  }

  async addFacts(state, texts, { attributedTo = 'user', source = 'auto', reason = 'tool' } = {}) {
    const facts = (Array.isArray(texts) ? texts : [texts])
      .map(text => String(text ?? '').trim())
      .filter(Boolean);
    if (facts.length === 0) return { status: 'skipped', reason: 'empty' };
    try {
      await this.ensureBackend();
      // The caller already decided what each fact is, so it must not be run
      // through extraction again: that is how short imperatives used to reach
      // the store verbatim.
      const result = await this.bridge.call(
        'add_facts',
        {
          facts,
          attributed_to: attributedTo,
          source,
          scope: this.scope,
        },
        this.config.bridgeRequestTimeoutMs,
      );
      const jobId = result?.job_id ?? null;
      if (jobId) state.pendingWrites.set(jobId, { texts: facts, at: Date.now() });
      state.backendDown = false;
      this.status(
        state,
        `已写入 ${facts.length} 条事实${jobId ? `（${jobId}）` : ''}，数秒后可检索；不要立即依赖它。`,
      );
      this.logger.info?.(`atom-memory: accepted ${facts.length} fact(s) from ${reason} (${jobId ?? 'sync'})`);
      return { status: 'accepted', job_id: jobId };
    } catch (error) {
      this.logger.warn?.(`atom-memory: add_facts failed (${reason}): ${error.message}`);
      this.enqueueRetry(facts, { attributedTo, source });
      this.status(state, '记忆写入暂不可用，已加入本地重试队列。');
      return { status: 'queued', reason: error.code ?? 'error' };
    }
  }

  enqueueRetry(texts, { attributedTo, source }) {
    this.retryQueue.push({ texts, attributedTo, source, attempts: 0, at: Date.now() });
    while (this.retryQueue.length > this.config.retryQueueMaxSize) this.retryQueue.shift();
  }

  async flush(state, reason) {
    if (!state || state.buffer.length === 0) return { flushed: 0 };
    const texts = state.buffer.map(item => item.content).filter(Boolean);
    const conversation = conversationOf(state.buffer);
    state.buffer = [];
    state.bufferTurns = 0;
    if (texts.length === 0) return { flushed: 0 };
    if (this.extractionMode === 'dsh') {
      return this.flushThroughDsh(state, texts, conversation, reason);
    }
    try {
      await this.ensureBackend();
      const result = await this.bridge.call(
        'add_fact',
        {
          texts,
          attributed_to: 'user',
          source: 'auto',
          background: true,
          scope: this.scope,
        },
        this.config.bridgeRequestTimeoutMs,
      );
      const jobId = result?.job_id ?? null;
      if (jobId) state.pendingWrites.set(jobId, { texts, at: Date.now() });
      this.status(state, `会话缓冲已兜底写入 ${texts.length} 条用户消息（${reason}）。`);
      this.logger.info?.(`atom-memory: flushed ${texts.length} buffered message(s) (${reason})`);
      return { flushed: texts.length };
    } catch (error) {
      this.logger.warn?.(`atom-memory: buffer flush failed (${reason}): ${error.message}`);
      this.enqueueRetry(texts, { attributedTo: 'user', source: 'auto' });
      return { flushed: 0, error: error.message };
    }
  }

  /**
   * Flush buffered messages by extracting with the DSH model first.
   *
   * Extraction failure drops the buffer instead of writing raw messages: a
   * degraded write is exactly how imperatives ("提交并推送") became memories,
   * so losing one buffer (§10 #5) is the cheaper failure.
   */
  async flushThroughDsh(state, texts, conversation, reason) {
    let facts;
    try {
      facts = await this.extractor.extract({ user: conversation });
    } catch (error) {
      this.status(state, '本次记忆抽取失败（DSH 模型不可用），这些消息未写入。');
      this.logger.warn?.(`atom-memory: DSH extraction failed (${reason}): ${error.message}`);
      return { flushed: 0, error: error.message };
    }
    if (facts.length === 0) {
      this.status(state, `本次会话没有值得长期保存的事实（${reason}）。`);
      this.logger.info?.(`atom-memory: DSH extraction found no fact in ${texts.length} message(s) (${reason})`);
      return { flushed: texts.length, extracted: 0 };
    }
    try {
      await this.ensureBackend();
      const result = await this.bridge.call(
        'add_facts',
        { facts, attributed_to: 'user', source: 'auto', scope: this.scope },
        this.config.bridgeRequestTimeoutMs,
      );
      this.status(state, `已抽取并写入 ${facts.length} 条事实（${reason}），数秒后可检索。`);
      this.logger.info?.(
        `atom-memory: DSH extraction produced ${facts.length} fact(s) from ${texts.length} message(s) (${reason})`,
      );
      return { flushed: texts.length, extracted: facts.length, memory_ids: result?.memory_ids ?? [] };
    } catch (error) {
      this.logger.warn?.(`atom-memory: writing DSH-extracted facts failed (${reason}): ${error.message}`);
      this.enqueueRetry(facts, { attributedTo: 'user', source: 'auto' });
      this.status(state, '记忆写入暂不可用，已加入本地重试队列。');
      return { flushed: 0, error: error.message };
    }
  }

  captureFromRules(state, matches) {
    if (!state || matches.length === 0) return;
    const facts = [...new Set(matches.map(match => match.fact))];
    this.status(state, `按确定性规则捕获 ${facts.length} 条（${[...new Set(matches.map(m => m.ruleId))].join(', ')}），已异步写入。`);
    void this.addFacts(state, facts, { attributedTo: 'user', source: 'auto', reason: 'rules' });
  }

  async forget(state, memoryId) {
    await this.ensureBackend();
    const result = await this.bridge.call(
      'forget',
      { memory_id: memoryId, scope: this.scope },
      this.config.bridgeRequestTimeoutMs,
    );
    if (state) {
      state.injectedIds.delete(memoryId);
      state.injected = state.injected.filter(memory => memory.id !== memoryId);
      this.status(state, `已删除 ${memoryId}，后续检索不会再返回（保留期内可在设置页恢复）。`);
    }
    return result;
  }

  // -- lifecycle ----------------------------------------------------------

  async onTurnStopping(state) {
    if (!state) return;
    const idleMs = Date.now() - state.lastActivityAt;
    const idleLimit = this.config.factBufferIdleMinutes * 60 * 1000;
    const shouldFlush =
      state.bufferTurns >= this.config.factBufferMaxTurns ||
      state.buffer.length >= this.config.factBufferMaxMessages ||
      (state.buffer.length > 0 && idleLimit > 0 && idleMs >= idleLimit);
    if (shouldFlush) void this.flush(state, 'threshold');
  }

  async onSessionEnd(state, reason) {
    if (!state) return;
    if (this.config.forcedFlushOnSessionEnd) {
      await Promise.race([
        this.flush(state, reason),
        new Promise(resolve => setTimeout(resolve, 5000)),
      ]);
    }
    if (state.pendingWrites.size > 0) {
      this.logger.warn?.(
        `atom-memory: session ${state.agentId} ended with ${state.pendingWrites.size} unconfirmed write(s)`,
      );
    }
    this.sessions.delete(state.agentId);
    this.stopTickerIfIdle();
  }

  async tick() {
    if (this.ticking || this.closed) return;
    this.ticking = true;
    try {
      if (this.sessions.size === 0) {
        this.stopTickerIfIdle();
        return;
      }
      if (this.bridge.available) await this.bridge.drain();
      for (const state of this.sessions.values()) {
        const idleLimit = this.config.factBufferIdleMinutes * 60 * 1000;
        if (state.buffer.length > 0 && idleLimit > 0 && Date.now() - state.lastActivityAt >= idleLimit) {
          void this.flush(state, 'idle');
        }
      }
      await this.retryPass();
    } finally {
      this.ticking = false;
    }
  }

  async retryPass() {
    if (this.retryQueue.length === 0 || this.closed) return;
    if (!this.bridge.available) {
      try {
        await this.ensureBackend();
      } catch {
        return;
      }
    }
    const pending = this.retryQueue;
    this.retryQueue = [];
    for (const item of pending) {
      try {
        await this.bridge.call(
          'add_facts',
          {
            facts: item.texts,
            attributed_to: item.attributedTo,
            source: item.source,
            scope: this.scope,
          },
          this.config.bridgeRequestTimeoutMs,
        );
        this.logger.info?.(`atom-memory: retried ${item.texts.length} fact(s) successfully`);
      } catch (error) {
        item.attempts += 1;
        if (item.attempts < this.config.retryMaxAttempts) {
          this.retryQueue.push(item);
        } else {
          this.logger.error?.(
            `atom-memory: dropping ${item.texts.length} fact(s) after ${item.attempts} failed retries: ${error.message}`,
          );
        }
      }
    }
    while (this.retryQueue.length > this.config.retryQueueMaxSize) this.retryQueue.shift();
  }

  async shutdown() {
    this.closed = true;
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    for (const state of [...this.sessions.values()]) {
      await this.onSessionEnd(state, 'plugin-unload');
    }
    await this.bridge.close();
  }

  // -- management (settings page) ----------------------------------------

  async listMemories(params) {
    await this.ensureBackend();
    return this.bridge.call('list_memories', { ...params, scope: this.scope }, this.config.bridgeRequestTimeoutMs);
  }

  async updateMemory(id, data) {
    await this.ensureBackend();
    return this.bridge.call(
      'update_memory',
      { memory_id: id, data, scope: this.scope },
      this.config.bridgeRequestTimeoutMs,
    );
  }

  async exportGraph(maxNodes) {
    await this.ensureBackend();
    return this.bridge.call(
      'export_graph',
      { max_nodes: maxNodes, min_edge_weight: 1, scope: this.scope },
      this.config.bridgeRequestTimeoutMs,
    );
  }

  async exportSnapshot(includeVectors) {
    await this.ensureBackend();
    return this.bridge.call(
      'export_snapshot',
      { include_vectors: includeVectors, scope: this.scope },
      Math.max(this.config.bridgeRequestTimeoutMs, 60000),
    );
  }

  async importSnapshot(bytes, mode, confirm) {
    await this.ensureBackend();
    return this.bridge.call(
      'import_snapshot',
      { bytes, mode, confirm, scope: this.scope },
      Math.max(this.config.bridgeRequestTimeoutMs, 120000),
    );
  }
}

export { SEARCH_LIMIT_ERROR, clip };
