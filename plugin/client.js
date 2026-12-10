/**
 * Memory settings page — the Client half of dsh-atom-memory.
 *
 * Mounted by the Cordis web shell from the `./client` export declared in
 * package.json. Registers one `settings.section` entry ("记忆") plus its nav
 * icon, and renders four tabs:
 *
 *   1. 查看记忆   — browse stored memory records.
 *   2. 查看记忆图 — the fact/edge graph, filtered by project.
 *   3. 旁路LLM    — the side/bypass model used for extraction.
 *   4. 用户画像   — the user-maintained `user.md` profile, edited here.
 *
 * The page talks to its own Host half over the loopback route that Host
 * registered on the web server. The route path carries a per-activation token
 * which the shell boot cannot know, so the first request goes through the
 * tokenless discovery endpoint the Host serves in front of it.
 *
 * Contract notes that shaped this file:
 *   - The factory runs long before boot finishes, so it must be side-effect
 *     free; JSX is unavailable, so elements are written with `createElement`.
 *   - Only the seed words the web shell provides may be required: react,
 *     react/jsx-runtime, react-dom, @deepseek-ai/cordis, zod,
 *     @deepseek-ai/dsh-client-store, @deepseek-ai/dsh-client-ui-primitives.
 *   - Styling uses theme tokens only; no literal colours, no iframes.
 */
window.__ModuleLoader__.load({
  id: 'dsh-atom-memory',
  factory(require) {
    const React = require('react')
    const { jsx, jsxs } = require('react/jsx-runtime')

    const NS = 'atom-memory'

    // Disposer of the dictionary registration the current run owns, kept at factory scope so a
    // re-apply in the same page can release the previous run's entries before re-registering.
    // The locale service keys dictionaries by namespace and rejects a locale that is still present.
    const localeRun = new Map()

    // ---------------------------------------------------------------------
    // Copy. Kept inline (the locale/*.json files are packaging surface only):
    // the Client locale service reads dictionaries from this bundle.
    // ---------------------------------------------------------------------
    const zh = {
      nav: '记忆',
      title: '记忆',
      intro: '查看已存储的记忆、按项目浏览记忆图，并维护模型在需要时会查询的用户画像。',
      tabs: {
        facts: '查看记忆',
        graph: '查看记忆图',
        llm: '旁路 LLM',
        profile: '用户画像',
      },
      loading: '正在读取…',
      refresh: '刷新',
      retry: '重试',
      search: '搜索',
      searchPlaceholder: '按内容或对象搜索记忆',
      project: '项目',
      allProjects: '全部项目',
      factType: '类型',
      allTypes: '全部类型',
      empty: '这里还没有记忆。记忆会在会话中按需自动写入。',
      emptyFiltered: '没有匹配当前筛选条件的记忆。',
      count: (n) => `共 ${n} 条`,
      shown: (n, total) => `显示 ${n} / ${total} 条`,
      needle: '内容',
      related: '关联',
      details: '详情',
      detailsClose: '收起',
      relatedCount: (n) => `${n} 条关联`,
      observed: '记录时间',
      attributed: '来源',
      confidence: '置信度',
      lifecycle: '状态',
      types: {
        progress: '进展',
        plan: '计划',
        blocker: '阻塞',
        decision: '决策',
        risk: '风险',
        cancelled: '取消',
        discussion: '讨论',
      },
      lifecycleValues: {
        candidate: '候选',
        active: '有效',
        retired: '已归档',
      },
      attributedValues: {
        user: '用户',
        agent: '助手',
        system: '系统',
        external: '外部',
      },
      graph: {
        intro: '按项目查看记忆之间的关系。选中一个项目后显示该项目的实体关系图。',
        empty: '该项目下还没有可显示的关系。',
        nodes: '节点',
        edges: '关系',
        noEdges: '没有已解析的关系',
        edgeTypes: {
          same_entity: '同一实体',
          refines: '细化',
          supports: '支持',
          depends_on: '依赖',
          before: '先于',
          contradicts: '冲突',
          supersedes: '取代',
          maps_to: '映射',
        },
      },
      llm: {
        intro: '旁路模型负责从对话中抽取记忆。它与会话模型分离：会话模型不写入记忆，抽取必须由旁路模型完成。',
        endpoint: '接口地址',
        endpointHint: 'OpenAI 兼容的 /v1 接口，例如 http://127.0.0.1:8888/v1。',
        model: '模型',
        modelHint: '例如 deepseek-v4.1-flash。',
        apiKey: 'API 密钥',
        apiKeyHint: '可填写环境变量名（大写字母与数字），或直接填写密钥。留空表示沿用已保存的值。',
        apiKeySaved: '已保存',
        apiKeyEnv: '已保存为环境变量名',
        apiKeyNone: '未设置',
        sessionEndpoint: '会话接口地址',
        sessionEndpointHint: '可选。当会话模型与旁路模型同源时必须留空，否则记忆写入会被拒绝。',
        save: '保存',
        saving: '正在保存…',
        saved: '已保存。',
        enabled: '记忆插件已启用',
        disabled: '记忆插件已停用',
        ready: '旁路模型已就绪',
        notReady: '旁路模型未配置，写入功能已停用',
        briefEnabled: '会话开始时注入记忆摘要',
        briefLimit: '摘要条数',
        briefTokens: '摘要 token 上限',
        invalidEndpoint: '接口地址必须以 http:// 或 https:// 开头。',
        invalidApiKey: '密钥不能包含空格、换行或其他控制字符；也可以填写保存它的环境变量名（如 DGX_CLUSTER_API_KEY）。',
        readOnly: '当前配置无法写入，请在配置文件中修改。',
      },
      profile: {
        intro: '用户画像由你自己维护，保存在 user.md。会话模型可以通过工具按需读取，但永远不会修改它。',
        placeholder: '用自然语言描述你自己，以及你希望助手如何与你协作。',
        save: '保存画像',
        saving: '正在保存…',
        saved: '已保存。',
        chars: (n, max) => `${n} / ${max} 字符`,
        missing: '尚未创建，保存后会写入 user.md。',
        path: '文件位置',
        updated: '最后更新',
        tool: '模型工具',
        toolName: 'read_user_profile',
        useTemplate: '填入模板',
        tooLong: (max) => `画像不能超过 ${max} 个字符。`,
      },
      error: {
        network: '无法连接到记忆插件，请确认插件仍在运行。',
        generic: '操作失败：',
      },
    }

    const en = {
      nav: 'Memory',
      title: 'Memory',
      intro:
        'Browse stored memories, explore the memory graph per project, and maintain the user profile the model can look up when it helps.',
      tabs: {
        facts: 'Memories',
        graph: 'Memory graph',
        llm: 'Side LLM',
        profile: 'User profile',
      },
      loading: 'Loading…',
      refresh: 'Refresh',
      retry: 'Retry',
      search: 'Search',
      searchPlaceholder: 'Search memories by statement or object',
      project: 'Project',
      allProjects: 'All projects',
      factType: 'Type',
      allTypes: 'All types',
      empty: 'No memories yet. They are written automatically during conversations.',
      emptyFiltered: 'No memories match the current filters.',
      count: (n) => `${n} total`,
      shown: (n, total) => `Showing ${n} of ${total}`,
      needle: 'Statement',
      related: 'Related',
      details: 'Details',
      detailsClose: 'Hide',
      relatedCount: (n) => (n === 1 ? '1 relation' : `${n} relations`),
      observed: 'Observed',
      attributed: 'Source',
      confidence: 'Confidence',
      lifecycle: 'Status',
      types: {
        progress: 'Progress',
        plan: 'Plan',
        blocker: 'Blocker',
        decision: 'Decision',
        risk: 'Risk',
        cancelled: 'Cancelled',
        discussion: 'Discussion',
      },
      lifecycleValues: {
        candidate: 'Candidate',
        active: 'Active',
        retired: 'Retired',
      },
      attributedValues: {
        user: 'User',
        agent: 'Agent',
        system: 'System',
        external: 'External',
      },
      graph: {
        intro:
          'Browse relationships between memories, one project at a time. Pick a project to see its entity graph.',
        empty: 'No relationships to show for this project yet.',
        nodes: 'Nodes',
        edges: 'Edges',
        noEdges: 'No resolved relationships',
        edgeTypes: {
          same_entity: 'Same entity',
          refines: 'Refines',
          supports: 'Supports',
          depends_on: 'Depends on',
          before: 'Before',
          contradicts: 'Contradicts',
          supersedes: 'Supersedes',
          maps_to: 'Maps to',
        },
      },
      llm: {
        intro:
          'The side model extracts memories from conversations. It is separate from the session model: the session model never writes memory, so extraction requires a side model.',
        endpoint: 'Endpoint',
        endpointHint: 'An OpenAI-compatible /v1 endpoint, such as http://127.0.0.1:8888/v1.',
        model: 'Model',
        modelHint: 'For example deepseek-v4.1-flash.',
        apiKey: 'API key',
        apiKeyHint:
          'An environment variable name (upper-case letters and digits) or a literal key. Leave blank to keep the saved value.',
        apiKeySaved: 'Saved',
        apiKeyEnv: 'Saved as an environment variable name',
        apiKeyNone: 'Not set',
        sessionEndpoint: 'Session endpoint',
        sessionEndpointHint:
          'Optional. Must stay blank when the session model shares this endpoint, otherwise memory writes are refused.',
        save: 'Save',
        saving: 'Saving…',
        saved: 'Saved.',
        enabled: 'Memory plugin is enabled',
        disabled: 'Memory plugin is disabled',
        ready: 'Side model is ready',
        notReady: 'Side model is not configured; writes are disabled',
        briefEnabled: 'Inject a memory brief at session start',
        briefLimit: 'Brief size',
        briefTokens: 'Brief token budget',
        readOnly: 'This configuration cannot be written from here; edit the profile file instead.',
        invalidEndpoint: 'The endpoint must start with http:// or https://.',
        invalidApiKey:
          'The key cannot contain spaces, line breaks or other control characters. You can also enter the name of the environment variable that holds it (such as DGX_CLUSTER_API_KEY).',
      },
      profile: {
        intro:
          'The user profile is yours to maintain and lives in user.md. The session model can read it through a tool when useful, but never edits it.',
        placeholder: 'Describe yourself, and how you want the assistant to work with you.',
        save: 'Save profile',
        saving: 'Saving…',
        saved: 'Saved.',
        chars: (n, max) => `${n} / ${max} characters`,
        missing: 'Not created yet. Saving writes user.md.',
        path: 'File',
        updated: 'Last updated',
        tool: 'Model tool',
        toolName: 'read_user_profile',
        useTemplate: 'Insert template',
        tooLong: (max) => `The profile cannot exceed ${max} characters.`,
      },
      error: {
        network: 'Could not reach the memory plugin. Check that it is still running.',
        generic: 'Request failed: ',
      },
    }

    // ---------------------------------------------------------------------
    // Styles. Theme tokens only, so light and dark both follow the shell.
    // ---------------------------------------------------------------------
    const CSS = `
.ams-section{max-width:760px;color:var(--dsw-alias-label-primary);flex-direction:column;gap:12px;display:flex}
.ams-heading{margin:0;font-size:18px;font-weight:600}
.ams-intro{color:var(--dsw-alias-label-tertiary);margin:0;font-size:13px;line-height:20px}
.ams-tabs{border-bottom:.5px solid var(--dsw-alias-border-l2);align-items:flex-end;gap:22px;margin-top:2px;display:flex}
.ams-tab{color:var(--dsw-alias-label-tertiary);font:inherit;cursor:pointer;background:0 0;border:0;padding:7px 1px 9px;font-size:13px;line-height:20px;position:relative}
.ams-tab[data-active=true]{color:var(--dsw-alias-label-primary)}
.ams-tab[data-active=true]:after,.ams-tab:focus-visible:after{background:var(--dsw-alias-label-primary);content:"";border-radius:2px 2px 0 0;height:2px;position:absolute;bottom:-1px;left:0;right:0}
.ams-tab:focus-visible{outline:var(--dsw-focus-ring-width) solid var(--dsw-focus-ring-color,var(--dsw-alias-state-business-primary));outline-offset:2px;color:var(--dsw-alias-label-primary);border-radius:2px}
.ams-panel{min-width:0;padding-top:2px;flex-direction:column;gap:12px;display:flex}
.ams-row{align-items:center;gap:8px;display:flex;flex-wrap:wrap}
.ams-control{font:inherit;font-size:13px;color:var(--dsw-alias-label-primary);background:var(--dsw-alias-surface-1);border:.5px solid var(--dsw-alias-border-l2);border-radius:6px;padding:5px 8px;line-height:20px;min-width:0}
.ams-control:focus-visible{outline:var(--dsw-focus-ring-width) solid var(--dsw-focus-ring-color,var(--dsw-alias-state-business-primary));outline-offset:1px}
.ams-search{flex:1 1 220px}
.ams-button{font:inherit;font-size:13px;line-height:20px;cursor:pointer;color:var(--dsw-alias-label-primary);background:var(--dsw-alias-surface-2);border:.5px solid var(--dsw-alias-border-l2);border-radius:6px;padding:5px 12px}
.ams-button:hover:not(:disabled){background:var(--dsw-alias-surface-3)}
.ams-button:disabled{cursor:default;opacity:.55}
.ams-button:focus-visible{outline:var(--dsw-focus-ring-width) solid var(--dsw-focus-ring-color,var(--dsw-alias-state-business-primary));outline-offset:1px}
.ams-button[data-variant=primary]{background:var(--dsw-alias-state-business-primary);border-color:transparent;color:var(--dsw-alias-label-inverse,#fff)}
.ams-card{background:var(--dsw-alias-surface-1);border:.5px solid var(--dsw-alias-border-l1);border-radius:8px;padding:10px 12px;flex-direction:column;gap:6px;display:flex}
.ams-head{align-items:flex-start;gap:10px;display:flex}
.ams-head .ams-statement{flex:1 1 auto;min-width:0}
.ams-details{flex:0 0 auto;display:inline-flex;align-items:center;gap:6px;padding:2px 8px;line-height:18px;font-size:12px}
.ams-badge{display:inline-flex;align-items:center;justify-content:center;min-width:16px;height:16px;padding:0 4px;border-radius:8px;font-size:11px;line-height:16px;font-variant-numeric:tabular-nums;background:var(--dsw-alias-state-business-primary);color:var(--dsw-alias-label-inverse,#fff)}
.ams-badge[data-empty=true]{background:var(--dsw-alias-surface-3);color:var(--dsw-alias-label-tertiary)}
.ams-cards{flex-direction:column;gap:8px;margin:0;padding:0;list-style:none;display:flex}
.ams-statement{margin:0;font-size:13px;line-height:20px;white-space:pre-wrap;word-break:break-word}
.ams-meta{color:var(--dsw-alias-label-tertiary);gap:10px;flex-wrap:wrap;font-size:12px;line-height:18px;display:flex}
.ams-chip{background:var(--dsw-alias-surface-2);border-radius:4px;padding:0 5px;font-size:12px;line-height:18px;color:var(--dsw-alias-label-secondary)}
.ams-empty{color:var(--dsw-alias-label-tertiary);margin:0;font-size:13px}
.ams-error{color:var(--dsw-alias-state-error-primary,var(--dsw-alias-label-primary));margin:0;font-size:13px}
.ams-ok{color:var(--dsw-alias-label-tertiary);margin:0;font-size:12px}
.ams-field{flex-direction:column;gap:4px;display:flex;max-width:460px}
.ams-label{color:var(--dsw-alias-label-secondary);font-size:12px;line-height:18px}
.ams-hint{color:var(--dsw-alias-label-tertiary);margin:0;font-size:12px;line-height:18px}
.ams-textarea{width:100%;min-height:220px;font-family:inherit;resize:vertical;box-sizing:border-box}
.ams-graph{flex-direction:column;gap:8px;display:flex}
.ams-gnode{background:var(--dsw-alias-surface-1);border:.5px solid var(--dsw-alias-border-l1);border-radius:8px;padding:8px 10px;flex-direction:column;gap:4px;display:flex}
.ams-edge{align-items:center;gap:6px;display:flex;flex-wrap:wrap;font-size:12px;line-height:18px}
.ams-arrow{color:var(--dsw-alias-label-tertiary)}
`

    // ---------------------------------------------------------------------
    // Host transport.
    // ---------------------------------------------------------------------
    const DISCOVERY_PATH = '/plugin/dsh-atom-memory/endpoint'

    let endpointPromise

    function endpoint() {
      if (endpointPromise === undefined) {
        endpointPromise = callRaw(DISCOVERY_PATH, { method: 'GET' })
          .then((payload) => {
            if (typeof payload?.path === 'string' && payload.path !== '') return payload.path
            throw new Error('the memory plugin did not return a route')
          })
          .catch((error) => {
            endpointPromise = undefined
            throw error
          })
      }
      return endpointPromise
    }

    /**
     * Drop the discovered path so the next call asks the discovery endpoint again.
     *
     * The Host mints the route token per activation (`index.js`), and a settings save restarts
     * the plugin: `configEditor.edit` resolves only after Loader reconciliation. So the path this
     * page learned when it mounted is dead from the first save onwards. Caching it for the life
     * of the page made the read that follows a save 404 against a route nobody owns any more, and
     * the page then reported "无法连接到记忆插件，请确认插件仍在运行。" about a plugin that was
     * running fine and had already stored the change.
     */
    function forgetEndpoint() {
      endpointPromise = undefined
    }

    /**
     * Backoff between attempts while the channel re-registers, in ms. The first attempt is
     * immediate; the rest cover the window in which the old route is gone and the new one is not
     * registered yet. ~2.2s in total: longer than any restart this page has to sit through, short
     * enough that a plugin which really is down still fails visibly.
     */
    const RESTART_BACKOFF_MS = [0, 80, 160, 320, 640, 1000]

    /**
     * True for the shapes a channel produces while its owner is restarting: the old path answers
     * with an empty 404/403 (the route went away with the fiber that registered it), discovery has
     * not come back yet, or the connection is refused outright. A `{problem}` reply is not one of
     * these — that is an answer, and it has to reach the caller unchanged.
     */
    function isRestartingChannel(error) {
      const message = String(error?.message ?? '')
      return (
        message === 'HTTP 404' ||
        message === 'HTTP 403' ||
        message === 'the memory plugin did not return a route' ||
        error instanceof TypeError
      )
    }

    function sleep(ms) {
      return new Promise((resolve) => {
        setTimeout(resolve, ms)
      })
    }

    function callRaw(path, init) {
      return fetch(path, { ...init, cache: 'no-store', credentials: 'same-origin' }).then(async (response) => {
        const text = await response.text()
        let payload
        try {
          payload = text === '' ? {} : JSON.parse(text)
        } catch {
          payload = { problem: text.slice(0, 400) }
        }
        if (!response.ok) {
          const detail = typeof payload?.problem === 'string' ? payload.problem : `HTTP ${response.status}`
          throw new Error(detail)
        }
        return payload
      })
    }

    async function callOnce(method, args) {
      const path = await endpoint()
      const url = `${path}?method=${encodeURIComponent(method)}`
      const payload = await callRaw(url, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(args ?? {}),
      })
      // Handlers report failure as `{problem}` with HTTP 200 so the page can say what is wrong.
      if (typeof payload?.problem === 'string') throw new Error(payload.problem)
      return payload
    }

    /**
     * One Host method, retried across a plugin restart.
     *
     * Every save restarts this plugin (see `forgetEndpoint`), so the read that follows one can
     * land while the old route is gone and the new one is not registered yet. Retrying is safe
     * because these methods are absolute setters — replaying `saveSettings` writes the same
     * values — and a `{problem}` answer is never retried: the Host answered, and the page owes
     * the user that answer rather than a delay.
     */
    async function call(method, args) {
      let failure
      for (const delay of RESTART_BACKOFF_MS) {
        if (delay > 0) await sleep(delay)
        try {
          return await callOnce(method, args)
        } catch (error) {
          // Anything that is not a restarting channel is the answer; hand it up immediately.
          if (!isRestartingChannel(error)) throw error
          failure = error
          // The path went stale, not the plugin: ask discovery for the current one before retrying.
          forgetEndpoint()
        }
      }
      throw failure
    }

    // ---------------------------------------------------------------------
    // Small helpers.
    // ---------------------------------------------------------------------
    /**
     * How the Host reads a side-LLM credential, and therefore what the page may reject.
     *
     * `src/config.js` resolves an `^[A-Z][A-Z0-9_]{2,63}$` value as the name of the environment
     * variable holding the key and every other non-empty value as the key itself, so both shapes
     * are legal and only two things are actually malformed: whitespace or control characters
     * (what a copy-paste from a terminal or a docs page drags along) and a value far too long to
     * be a key. A minimum length is deliberately not checked — keys for the local, OpenAI-
     * compatible gateways AMS is pointed at are routinely shorter than eight characters, and
     * refusing them showed a red error the user could not act on: the value was already what the
     * Host accepts. `src/settings-api.js` applies the same rule on the Host side.
     */
    const API_KEY_ENV_NAME = /^[A-Z][A-Z0-9_]{2,63}$/
    const API_KEY_MAX = 512

    function acceptableApiKey(value) {
      if (API_KEY_ENV_NAME.test(value)) return true
      return value.length <= API_KEY_MAX && !/[\s\u0000-\u001f\u007f]/.test(value)
    }

    function formatTime(value) {
      if (typeof value !== 'string' || value === '') return ''
      const stamp = new Date(value.includes('T') ? value : value.replace(' ', 'T') + 'Z')
      if (Number.isNaN(stamp.getTime())) return value
      return stamp.toLocaleString()
    }

    function plural(entries) {
      return Array.isArray(entries) ? entries : []
    }

    function useAsync(run, deps) {
      const [state, setState] = React.useState({ status: 'loading', data: undefined, error: undefined })
      const [nonce, setNonce] = React.useState(0)
      React.useEffect(() => {
        let live = true
        setState({ status: 'loading', data: undefined, error: undefined })
        run()
          .then((data) => {
            if (live) setState({ status: 'ready', data, error: undefined })
          })
          .catch((error) => {
            if (live) setState({ status: 'failed', data: undefined, error: String(error?.message ?? error) })
          })
        return () => {
          live = false
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
      }, [...deps, nonce])
      return [state, () => setNonce((n) => n + 1)]
    }

    function Loading({ t }) {
      return jsx('p', { className: 'ams-empty', children: t.loading })
    }

    function Failure({ t, error, onRetry }) {
      return jsxs('div', {
        className: 'ams-panel',
        children: [
          jsx('p', { className: 'ams-error', children: t.error.network }),
          jsx('p', { className: 'ams-hint', children: error }),
          jsx('button', { type: 'button', className: 'ams-button', onClick: onRetry, children: t.retry }),
        ],
      })
    }

    function typeLabel(t, value) {
      return t.types[value] ?? value
    }

    // ---------------------------------------------------------------------
    // Tab 1: browse memories.
    // ---------------------------------------------------------------------
    function FactsTab({ t, overview, onChanged }) {
      const [needle, setNeedle] = React.useState('')
      const [project, setProject] = React.useState('')
      const [factType, setFactType] = React.useState('')
      const [expanded, setExpanded] = React.useState(undefined)
      const [details, setDetails] = React.useState({})
      const [state, reload] = useAsync(
        () =>
          call('facts', {
            query: needle.trim() === '' ? undefined : needle.trim(),
            project: project === '' ? undefined : project,
            factType: factType === '' ? undefined : factType,
            limit: 100,
          }),
        [needle, project, factType],
      )

      const projects = plural(overview?.projects).map((row) => row.project ?? row)
      const types = plural(overview?.byType).map((row) => row.factType ?? row)

      return jsxs('div', {
        className: 'ams-panel',
        children: [
          jsxs('div', {
            className: 'ams-row',
            children: [
              jsx('input', {
                className: 'ams-control ams-search',
                type: 'search',
                value: needle,
                placeholder: t.searchPlaceholder,
                'aria-label': t.search,
                onChange: (event) => setNeedle(event.currentTarget.value),
              }),
              jsxs('select', {
                className: 'ams-control',
                value: project,
                'aria-label': t.project,
                onChange: (event) => setProject(event.currentTarget.value),
                children: [
                  jsx('option', { value: '', children: t.allProjects }),
                  ...projects.map((row) =>
                    jsx('option', { value: row, children: row }, `p-${row}`),
                  ),
                ],
              }),
              jsxs('select', {
                className: 'ams-control',
                value: factType,
                'aria-label': t.factType,
                onChange: (event) => setFactType(event.currentTarget.value),
                children: [
                  jsx('option', { value: '', children: t.allTypes }),
                  ...types.map((row) =>
                    jsx('option', { value: row, children: typeLabel(t, row) }, `t-${row}`),
                  ),
                ],
              }),
              jsx('button', {
                type: 'button',
                className: 'ams-button',
                onClick: () => {
                  reload()
                  onChanged()
                },
                children: t.refresh,
              }),
            ],
          }),
          state.status === 'loading'
            ? jsx(Loading, { t })
            : state.status === 'failed'
              ? jsx(Failure, { t, error: state.error, onRetry: reload })
              : renderList(),
        ],
      })

      function renderList() {
        const rows = plural(state.data?.items)
        const total = typeof state.data?.total === 'number' ? state.data.total : rows.length
        if (rows.length === 0) {
          const filtered = needle.trim() !== '' || project !== '' || factType !== ''
          return jsx('p', { className: 'ams-empty', children: filtered ? t.emptyFiltered : t.empty })
        }
        return jsxs('div', {
          className: 'ams-panel',
          children: [
            jsx('p', { className: 'ams-hint', children: rows.length === total ? t.count(total) : t.shown(rows.length, total) }),
            jsx('ul', {
              className: 'ams-cards',
              children: rows.map((row) => {
                const open = expanded === row.id
                // Prefer the opened payload once it exists: it is the authoritative
                // edge list, while `edgeCount` is the list-time count. Showing "0"
                // before either is known would claim a fact has no relations.
                const loaded = details[row.id]
                const edgeCount =
                  loaded !== undefined
                    ? plural(loaded.edges).length
                    : typeof row.edgeCount === 'number'
                      ? row.edgeCount
                      : undefined
                return jsxs(
                  'li',
                  {
                    className: 'ams-card',
                    children: [
                      jsxs('div', {
                        className: 'ams-head',
                        children: [
                          jsx('p', { className: 'ams-statement', children: row.statement }),
                          jsxs('button', {
                            type: 'button',
                            className: 'ams-button ams-details',
                            'aria-expanded': open,
                            onClick: () => {
                              const next = open ? undefined : row.id
                              setExpanded(next)
                              if (next !== undefined) void detail(next)
                            },
                            children: [
                              jsx('span', { children: open ? t.detailsClose : t.details }),
                              edgeCount === undefined
                                ? null
                                : jsx(
                                    'span',
                                    {
                                      className: 'ams-badge',
                                      'data-empty': edgeCount === 0,
                                      title: t.relatedCount(edgeCount),
                                      children: String(edgeCount),
                                    },
                                    'badge',
                                  ),
                            ],
                          }),
                        ],
                      }),
                      jsxs('div', {
                        className: 'ams-meta',
                        children: [
                          jsx('span', { className: 'ams-chip', children: typeLabel(t, row.factType) }),
                          row.project ? jsx('span', { children: row.project }) : null,
                          jsx('span', {
                            children: t.lifecycleValues[row.lifecycle] ?? row.lifecycle ?? '',
                          }),
                          jsx('span', { children: formatTime(row.observedAt) }),
                        ],
                      }),
                      open ? renderDetail(row) : null,
                    ],
                  },
                  `f-${row.id}`,
                )
              }),
            }),
          ],
        })
      }

      function renderDetail(row) {
        const extra = details[row.id]
        if (extra === undefined) return jsx('p', { className: 'ams-hint', children: t.loading })
        const fact = extra.fact ?? row
        const lines = []
        if (typeof fact.attribution === 'string' && fact.attribution !== '') {
          lines.push(
            jsx('span', { children: `${t.attributed}: ${t.attributedValues[fact.attribution] ?? fact.attribution}` }, 'attr'),
          )
        }
        if (typeof fact.confidence === 'number') {
          lines.push(jsx('span', { children: `${t.confidence}: ${fact.confidence.toFixed(2)}` }, 'conf'))
        }
        const entities = plural(extra.entities)
        if (entities.length > 0) {
          lines.push(jsx('span', { children: `${t.related}: ${entities.join(', ')}` }, 'anchors'))
        }
        const edges = plural(extra.edges)
        return jsxs('div', {
          className: 'ams-panel',
          children: [
            lines.length === 0 ? null : jsx('div', { className: 'ams-meta', children: lines }),
            edges.length === 0
              ? jsx('p', { className: 'ams-hint', children: t.graph.noEdges })
              : jsx('div', {
                  className: 'ams-graph',
                  children: edges.map((edge, index) => {
                    // `from`/`to` are ids; the neighbour's text travels alongside as
                    // `peerStatement` with `direction` saying which side this fact sits on.
                    const outward = edge.direction !== 'in'
                    const peer = edge.peerStatement ?? edge.peer
                    return jsxs(
                      'div',
                      {
                        className: 'ams-edge',
                        children: [
                          jsx('span', { children: outward ? fact.statement : peer }),
                          jsx('span', { className: 'ams-arrow', children: outward ? '→' : '←' }),
                          jsx('span', { children: outward ? peer : fact.statement }),
                          jsx('span', {
                            className: 'ams-chip',
                            children: t.graph.edgeTypes[edge.etype] ?? edge.etype,
                          }),
                        ],
                      },
                      `e-${index}`,
                    )
                  }),
                }),
          ],
        })
      }

      async function detail(id) {
        try {
          const value = await call('fact', { id })
          setDetails((current) => ({ ...current, [id]: value ?? {} }))
        } catch {
          setDetails((current) => ({ ...current, [id]: {} }))
        }
      }
    }

    // ---------------------------------------------------------------------
    // Tab 2: memory graph, per project.
    // ---------------------------------------------------------------------
    function GraphTab({ t, overview }) {
      const projectNames = plural(overview?.projects).map((row) => row.project ?? row)
      const [project, setProject] = React.useState(
        projectNames.includes('global') ? 'global' : (projectNames[0] ?? 'global'),
      )
      const [state, reload] = useAsync(() => call('graph', { project, limit: 200 }), [project])

      return jsxs('div', {
        className: 'ams-panel',
        children: [
          jsx('p', { className: 'ams-intro', children: t.graph.intro }),
          jsxs('div', {
            className: 'ams-row',
            children: [
              jsx('span', { className: 'ams-label', children: t.project }),
              jsxs('select', {
                className: 'ams-control',
                value: project,
                'aria-label': t.project,
                onChange: (event) => setProject(event.currentTarget.value),
                children: projectNames.length === 0
                  ? jsx('option', { value: project, children: project })
                  : projectNames.map((row) => jsx('option', { value: row, children: row }, `gp-${row}`)),
              }),
              jsx('button', { type: 'button', className: 'ams-button', onClick: reload, children: t.refresh }),
            ],
          }),
          state.status === 'loading'
            ? jsx(Loading, { t })
            : state.status === 'failed'
              ? jsx(Failure, { t, error: state.error, onRetry: reload })
              : renderGraph(),
        ],
      })

      function renderGraph() {
        const nodes = plural(state.data?.nodes)
        const edges = plural(state.data?.edges)
        if (nodes.length === 0) return jsx('p', { className: 'ams-empty', children: t.graph.empty })
        const byId = new Map(nodes.map((node) => [node.id, node]))
        const degree = new Map()
        for (const edge of edges) {
          degree.set(edge.source, (degree.get(edge.source) ?? 0) + 1)
          degree.set(edge.target, (degree.get(edge.target) ?? 0) + 1)
        }
        return jsxs('div', {
          className: 'ams-panel',
          children: [
            jsxs('p', {
              className: 'ams-hint',
              children: [`${t.graph.nodes}: ${nodes.length}`, ' · ', `${t.graph.edges}: ${edges.length}`],
            }),
            jsx('div', {
              className: 'ams-graph',
              children: nodes.map((node) =>
                jsxs(
                  'div',
                  {
                    className: 'ams-gnode',
                    children: [
                      jsx('p', { className: 'ams-statement', children: node.statement ?? node.id }),
                      jsxs('div', {
                        className: 'ams-meta',
                        children: [
                          jsx('span', { className: 'ams-chip', children: typeLabel(t, node.factType) }),
                          jsx('span', { children: `${t.graph.edges}: ${degree.get(node.id) ?? 0}` }),
                          jsx('span', { children: formatTime(node.observedAt) }),
                        ],
                      }),
                    ],
                  },
                  `n-${node.id}`,
                ),
              ),
            }),
            edges.length === 0
              ? null
              : jsx('div', {
                  className: 'ams-graph',
                  children: edges.map((edge, index) =>
                    jsxs(
                      'div',
                      {
                        className: 'ams-edge',
                        children: [
                          jsx('span', { children: byId.get(edge.source)?.statement ?? edge.source }),
                          jsx('span', { className: 'ams-arrow', children: '→' }),
                          jsx('span', { children: byId.get(edge.target)?.statement ?? edge.target }),
                          jsx('span', {
                            className: 'ams-chip',
                            children: t.graph.edgeTypes[edge.etype] ?? edge.etype,
                          }),
                        ],
                      },
                      `ge-${index}`,
                    ),
                  ),
                }),
          ],
        })
      }
    }

    // ---------------------------------------------------------------------
    // Tab 3: side LLM settings.
    // ---------------------------------------------------------------------
    function LlmTab({ t, onSaved }) {
      const [state, reload] = useAsync(() => call('settings', {}), [])
      const [form, setForm] = React.useState(undefined)
      const [busy, setBusy] = React.useState(false)
      const [notice, setNotice] = React.useState(undefined)
      const [problem, setProblem] = React.useState(undefined)

      React.useEffect(() => {
        if (state.status !== 'ready' || form !== undefined) return
        const ams = state.data?.ams ?? {}
        const brief = state.data?.brief ?? {}
        setForm({
          endpoint: typeof ams.endpoint === 'string' ? ams.endpoint : '',
          model: typeof ams.model === 'string' ? ams.model : '',
          apiKey: '',
          sessionEndpoint: typeof ams.sessionEndpoint === 'string' ? ams.sessionEndpoint : '',
          briefEnabled: Boolean(brief.enabled),
        })
      }, [state.status, state.data, form])

      if (state.status === 'loading') return jsx(Loading, { t })
      if (state.status === 'failed') return jsx(Failure, { t, error: state.error, onRetry: reload })

      const data = state.data ?? {}
      const ams = data.ams ?? {}
      const brief = data.brief ?? {}
      const writable = data.writable !== false
      const keyKind = ams.apiKeyKind ?? 'none'

      // The form is seeded from the fetched settings by an effect, so one render
      // happens with `status: 'ready'` and no form yet. Reading `form.endpoint`
      // there threw and took the whole settings section down with it, so the
      // controls render disabled-but-present until the seed lands.
      if (form === undefined) return jsx(Loading, { t })

      function update(patch) {
        setForm({ ...form, ...patch })
        setNotice(undefined)
        setProblem(undefined)
      }

      async function save() {
        setProblem(undefined)
        setNotice(undefined)
        const endpoint = form.endpoint.trim()
        if (endpoint !== '' && !/^https?:\/\/\S+$/i.test(endpoint)) {
          setProblem(t.llm.invalidEndpoint)
          return
        }
        const apiKey = form.apiKey.trim()
        if (apiKey !== '' && !acceptableApiKey(apiKey)) {
          setProblem(t.llm.invalidApiKey)
          return
        }
        setBusy(true)
        try {
          await call('saveSettings', {
            ams: {
              endpoint,
              model: form.model.trim(),
              // Blank means "keep what is stored"; the Host deletes only on an explicit empty
              // string, so an untouched field must not travel as one.
              ...(apiKey === '' ? {} : { apiKey }),
              sessionEndpoint: form.sessionEndpoint.trim(),
            },
            brief: { enabled: Boolean(form.briefEnabled) },
          })
          setNotice(t.llm.saved)
          setForm({ ...form, apiKey: '' })
          // The save restarted the plugin, so the path learned at mount is dead now. Re-discover
          // on the reload below instead of spending a 404 — and a visible failure state — on it.
          forgetEndpoint()
          reload()
          onSaved()
        } catch (error) {
          setProblem(String(error?.message ?? error))
        } finally {
          setBusy(false)
        }
      }

      return jsxs('div', {
        className: 'ams-panel',
        children: [
          jsx('p', { className: 'ams-intro', children: t.llm.intro }),
          jsx('div', {
            className: 'ams-meta',
            children: [
              jsx('span', { className: 'ams-chip', children: data.plugin?.enabled ? t.llm.enabled : t.llm.disabled }, 'state'),
              jsx(
                'span',
                {
                  className: 'ams-chip',
                  children: data.plugin?.sideLlmReady ? t.llm.ready : t.llm.notReady,
                },
                'ready',
              ),
            ],
          }),
          jsxs('div', {
            className: 'ams-field',
            children: [
              jsx('label', { className: 'ams-label', children: t.llm.endpoint }, 'label'),
              jsx(
                'input',
                {
                  className: 'ams-control',
                  type: 'url',
                  value: form.endpoint,
                  disabled: !writable || busy,
                  onChange: (event) => update({ endpoint: event.currentTarget.value }),
                },
                'input',
              ),
              jsx('p', { className: 'ams-hint', children: t.llm.endpointHint }, 'hint'),
            ],
          }),
          jsxs('div', {
            className: 'ams-field',
            children: [
              jsx('label', { className: 'ams-label', children: t.llm.model }),
              jsx('input', {
                className: 'ams-control',
                type: 'text',
                value: form.model,
                disabled: !writable || busy,
                onChange: (event) => update({ model: event.currentTarget.value }),
              }),
              jsx('p', { className: 'ams-hint', children: t.llm.modelHint }),
            ],
          }),
          jsxs('div', {
            className: 'ams-field',
            children: [
              jsx('label', { className: 'ams-label', children: t.llm.apiKey }),
              jsx('input', {
                className: 'ams-control',
                type: 'password',
                // `off` is not honoured for password inputs: the browser fills a saved credential
                // into this field, the page then shows masked characters the user never typed and
                // fails them against its own rule. `new-password` is the value that says "this is
                // not a login form" and stops the fill at the source.
                autoComplete: 'new-password',
                name: 'ams-side-llm-api-key',
                value: form.apiKey,
                placeholder:
                  keyKind === 'env' ? t.llm.apiKeyEnv : keyKind === 'literal' ? t.llm.apiKeySaved : t.llm.apiKeyNone,
                disabled: !writable || busy,
                onChange: (event) => update({ apiKey: event.currentTarget.value }),
              }),
              jsx('p', { className: 'ams-hint', children: t.llm.apiKeyHint }),
            ],
          }),
          jsxs('div', {
            className: 'ams-field',
            children: [
              jsx('label', { className: 'ams-label', children: t.llm.sessionEndpoint }),
              jsx('input', {
                className: 'ams-control',
                type: 'url',
                value: form.sessionEndpoint,
                disabled: !writable || busy,
                onChange: (event) => update({ sessionEndpoint: event.currentTarget.value }),
              }),
              jsx('p', { className: 'ams-hint', children: t.llm.sessionEndpointHint }),
            ],
          }),
          problem === undefined ? null : jsx('p', { className: 'ams-error', children: problem }),
          notice === undefined ? null : jsx('p', { className: 'ams-ok', children: notice }),
          jsx('label', {
            className: 'ams-row',
            children: [
              jsx(
                'input',
                {
                  type: 'checkbox',
                  checked: Boolean(form.briefEnabled),
                  disabled: !writable || busy,
                  onChange: (event) => update({ briefEnabled: event.currentTarget.checked }),
                },
                'toggle',
              ),
              jsx('span', { className: 'ams-label', children: t.llm.briefEnabled }, 'label'),
            ],
          }),
          writable
            ? jsx('div', {
                className: 'ams-row',
                children: jsx('button', {
                  type: 'button',
                  className: 'ams-button',
                  'data-variant': 'primary',
                  disabled: busy,
                  onClick: save,
                  children: busy ? t.llm.saving : t.llm.save,
                }),
              })
            : jsx('p', { className: 'ams-hint', children: t.llm.readOnly }),
          // `isolationWarning` is the Host's own sentence for the case it checks and refuses:
          // the session model sharing the side model's endpoint makes memory writes pointless.
          typeof data.isolationWarning === 'string' && data.isolationWarning !== ''
            ? jsx('p', { className: 'ams-error', children: data.isolationWarning })
            : null,
        ],
      })
    }

    // ---------------------------------------------------------------------
    // Tab 4: user profile.
    // ---------------------------------------------------------------------
    function ProfileTab({ t }) {
      const [state, reload] = useAsync(() => call('profile', {}), [])
      const [text, setText] = React.useState(undefined)
      const [busy, setBusy] = React.useState(false)
      const [notice, setNotice] = React.useState(undefined)
      const [problem, setProblem] = React.useState(undefined)

      React.useEffect(() => {
        if (state.status !== 'ready' || text !== undefined) return
        setText(typeof state.data?.text === 'string' ? state.data.text : '')
      }, [state.status, state.data, text])

      if (state.status === 'loading') return jsx(Loading, { t })
      if (state.status === 'failed') return jsx(Failure, { t, error: state.error, onRetry: reload })

      const data = state.data ?? {}
      const max = typeof data.maxChars === 'number' ? data.maxChars : 20000
      const value = text ?? ''

      async function save() {
        setProblem(undefined)
        setNotice(undefined)
        if (value.length > max) {
          setProblem(t.profile.tooLong(max))
          return
        }
        setBusy(true)
        try {
          await call('saveProfile', { text: value })
          setNotice(t.profile.saved)
          reload()
        } catch (error) {
          setProblem(String(error?.message ?? error))
        } finally {
          setBusy(false)
        }
      }

      return jsxs('div', {
        className: 'ams-panel',
        children: [
          jsx('p', { className: 'ams-intro', children: t.profile.intro }),
          jsxs('div', {
            className: 'ams-meta',
            children: [
              jsx('span', { children: `${t.profile.path}: ${data.path ?? ''}` }),
              data.exists === false
                ? jsx('span', { className: 'ams-chip', children: t.profile.missing })
                : data.updatedAt
                  ? jsx('span', { children: `${t.profile.updated}: ${formatTime(data.updatedAt)}` })
                  : null,
              jsx('span', { children: `${t.profile.tool}: ${t.profile.toolName}` }),
            ],
          }),
          jsx('textarea', {
            className: 'ams-control ams-textarea',
            value,
            placeholder: t.profile.placeholder,
            spellCheck: false,
            disabled: busy,
            onChange: (event) => {
              setText(event.currentTarget.value)
              setNotice(undefined)
              setProblem(undefined)
            },
          }),
          jsx('p', { className: 'ams-hint', children: t.profile.chars(value.length, max) }),
          problem === undefined ? null : jsx('p', { className: 'ams-error', children: problem }),
          notice === undefined ? null : jsx('p', { className: 'ams-ok', children: notice }),
          jsx('div', {
            className: 'ams-row',
            children: [
              jsx(
                'button',
                {
                  type: 'button',
                  className: 'ams-button',
                  'data-variant': 'primary',
                  disabled: busy || (data.exists !== false && value === (typeof data.text === 'string' ? data.text : '')),
                  onClick: save,
                  children: busy ? t.profile.saving : t.profile.save,
                },
                'save',
              ),
              jsx(
                'button',
                {
                  type: 'button',
                  className: 'ams-button',
                  disabled: busy,
                  onClick: () => {
                    setText(typeof data.template === 'string' ? data.template : '')
                    setNotice(undefined)
                    setProblem(undefined)
                  },
                  children: t.profile.useTemplate,
                },
                'template',
              ),
            ],
          }),
        ],
      })
    }

    // ---------------------------------------------------------------------
    // The section.
    // ---------------------------------------------------------------------
    // The active locale id, published by `apply` from the real locale service.
    // A `settings.section` owner passes only `{ close }`, so the section cannot
    // read a locale face from props; asking the service keeps the copy in sync
    // with the shell's language switch without inventing an inject key.
    let activeLocaleId;
    let ctxLocale;

    function readLocaleId(bound) {
      // The service snapshot is `{ active, locales, revision }` — the id lives on
      // `active`, not `id`. Reading the wrong field silently pinned every page to
      // the Chinese fallback.
      const fromProp = bound?.getLocale?.()?.active
      if (typeof fromProp === 'string') return fromProp
      if (typeof activeLocaleId === 'string') return activeLocaleId
      try {
        const direct = ctxLocale?.getSnapshot?.()?.active
        if (typeof direct === 'string') return direct
      } catch {
        /* the service may not answer during teardown; fall through to the default */
      }
      return undefined
    }

    function pickCopy(bound) {
      // Fall back to Chinese, so the page never renders untranslated keys.
      const id = readLocaleId(bound)
      return typeof id === 'string' && /^en/i.test(id) ? en : zh
    }

    function MemorySection({ locale: bound }) {
      const [tab, setTab] = React.useState('facts')
      const [version, setVersion] = React.useState(0)
      // `settings.section` declares no inject faces, so the owner passes only
      // `{ close }` — the copy has to follow the shell's `locale/change` event
      // instead of a prop. The counter is a re-render trigger only.
      const [, bumpLocale] = React.useState(0)

      React.useEffect(() => {
        // LocaleFace exposes `subscribe`, not an event emitter; the service bumps
        // its revision on a locale switch and on late dictionary registration.
        if (typeof ctxLocale?.subscribe !== 'function') return undefined
        try {
          return ctxLocale.subscribe(() => bumpLocale((n) => n + 1))
        } catch {
          return undefined
        }
      }, [])

      const t = pickCopy(bound)

      const [overview, reloadOverview] = useAsync(() => call('overview', {}), [version])

      const tabs = [
        ['facts', t.tabs.facts],
        ['graph', t.tabs.graph],
        ['llm', t.tabs.llm],
        ['profile', t.tabs.profile],
      ]

      return jsxs('section', {
        className: 'ams-section',
        children: [
          // Stylesheet as an element, not a side effect: a bundle's factory only gets
          // `require` (the `styles` builtin exists only for runtime-authored dynamic
          // plugins), so a <style> child is the disposal-safe way to ship package CSS —
          // React removes it when this section unmounts.
          jsx('style', { children: CSS }),
          jsx('h2', { className: 'ams-heading', children: t.title }),
          jsx('p', { className: 'ams-intro', children: t.intro }),
          // A missing or unreadable store must not look like "you have no memories yet": the
          // overview reports `problem` and zero counts at the same time.
          typeof overview.data?.problem === 'string' && overview.data.problem !== ''
            ? jsx('p', { className: 'ams-error', children: overview.data.problem })
            : null,
          jsx('div', {
            className: 'ams-tabs',
            role: 'tablist',
            children: tabs.map(([id, label]) =>
              jsx(
                'button',
                {
                  type: 'button',
                  role: 'tab',
                  className: 'ams-tab',
                  'data-tab-id': id,
                  'data-active': tab === id,
                  'aria-selected': tab === id,
                  onClick: () => setTab(id),
                  children: label,
                },
                id,
              ),
            ),
          }),
          jsx('div', {
            className: 'ams-panel',
            role: 'tabpanel',
            children:
              overview.status === 'loading'
                ? jsx(Loading, { t })
                : overview.status === 'failed'
                  ? jsx(Failure, { t, error: overview.error, onRetry: reloadOverview })
                  : tab === 'facts'
                    ? jsx(FactsTab, { t, overview: overview.data, onChanged: reloadOverview })
                    : tab === 'graph'
                      ? jsx(GraphTab, { t, overview: overview.data })
                      : tab === 'llm'
                        ? jsx(LlmTab, { t, onSaved: reloadOverview })
                        : jsx(ProfileTab, { t }),
          }),
        ],
      })
    }

    const plugin = {
      inject: ['locale', 'slots'],
      apply(ctx) {
        // A reload re-runs this factory in the page that already holds the previous run's
        // dictionaries, and `locale.register` refuses a namespace+locale pair that is still
        // present. Drop our own previous registration first so a re-apply is idempotent
        // instead of failing the whole plugin sync with "already has locale".
        const previous = localeRun.get(NS)
        if (previous !== undefined) {
          localeRun.delete(NS)
          try {
            previous()
          } catch {
            /* a torn-down run already released it; registering again is still correct */
          }
        }
        const disposeLocale = ctx.locale.register(NS, { zh, en })
        localeRun.set(NS, disposeLocale)
        ctx.effect(() => () => {
          disposeLocale()
          if (localeRun.get(NS) === disposeLocale) localeRun.delete(NS)
        }, 'atom-memory: locale')

        const translate = ctx.locale.bind(NS)
        ctxLocale = ctx.locale
        try {
          // `LocaleSnapshot` carries the active id on `active` (plus locales/revision).
          activeLocaleId = ctx.locale.getLocale?.()?.active
        } catch {
          activeLocaleId = undefined
        }

        ctx.slots.inject('settings.section', () =>
          ctx.slots.register(
            {
              // `settings.section` declares no inject faces and the shell reads only
              // id/order/label off an entry, so the copy is not supplied here: the
              // component asks the locale service directly (see `readLocaleId`).
              name: 'settings.section',
              id: 'atom-memory',
              order: 25,
              label: () => translate('nav'),
            },
            MemorySection,
          ),
        )

        ctx.slots.inject('settings.section.icon', () =>
          ctx.slots.register(
            {
              name: 'settings.section.icon',
              id: 'atom-memory',
            },
            NavIcon,
          ),
        )
      },
    }

    function NavIcon(props) {
      const size = typeof props?.size === 'number' ? props.size : 16
      return jsxs('svg', {
        width: size,
        height: size,
        viewBox: '0 0 16 16',
        fill: 'none',
        'aria-hidden': 'true',
        // The owner passes `active`; the shell colours siblings by currentColor, so only
        // the emphasis weight changes here and theme tokens keep handling the hue.
        strokeWidth: props?.active === true ? 1.55 : 1.2,
        children: [
          jsx('path', {
            d: 'M8 2.5c2.2 0 3.9 1.2 3.9 2.9 0 1.2-.9 2.1-2.2 2.5 1.5.4 2.4 1.4 2.4 2.7 0 1.8-1.7 3-4.1 3-2.4 0-4.1-1.2-4.1-3 0-1.3.9-2.3 2.4-2.7-1.3-.4-2.2-1.3-2.2-2.5C4.1 3.7 5.8 2.5 8 2.5Z',
            stroke: 'currentColor',
            strokeWidth: 1.2,
            strokeLinejoin: 'round',
          }),
        ],
      })
    }

    return plugin
  },
})