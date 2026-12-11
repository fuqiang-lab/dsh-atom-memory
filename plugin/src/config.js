/**
 * Configuration, resolved once at load.
 *
 * Every knob is here rather than in a settings service: this plugin's whole value is that it
 * runs without being asked to, so the things a user might want to change are the things that
 * decide *when* it runs (which hook, how often) and *whether* it can (where Python is, which
 * model summarises).
 *
 * Defaults are chosen so that the plugin is useful with only `db` filled in, and fail loudly
 * in the one case where "useful" would be a lie: no side LLM means no extraction and no
 * checkpoint note, so that is reported at load rather than on the first hook.
 */

/** Answers AMS's isolation check, so the side LLM can never be this endpoint. */
export const SESSION_LLM_ENDPOINT_ENV = 'DSH_AMS_SESSION_LLM_ENDPOINT';

/**
 * Overrides the Harness home directory that relative paths resolve against.
 *
 * That home is the active *profile* (`~/.dsh/profiles/<name>`): it is what a relative
 * `server.db` in a profile's patch means, and what a relative `profile.file` means. It is not
 * where the default database lives — that default is keyed to the user home so every profile
 * shares one memory (see {@link DEFAULT_DB}).
 *
 * The override exists for installs that want a second, isolated tree: a test that must not
 * touch the real database, or a portable install on a USB drive. Without it the only way to
 * relocate is to fake `homedir()`, which means the tested path is not the shipped path.
 *
 * An empty value is ignored rather than honoured, so `DSH_HOME=` un-sets the override instead
 * of resolving every path against the empty string.
 */
export const HOME_ENV = 'DSH_HOME';

/**
 * How a credential is told apart from the name of the variable holding it.
 *
 * Exported because the settings page has to apply the same split on the way in
 * (`src/settings-api.js`), and two copies of the pattern are two chances to disagree about what
 * the user just saved.
 */
export const API_KEY_ENV_NAME = /^[A-Z][A-Z0-9_]{2,63}$/;

/**
 * Where a memory lives when nobody says otherwise, relative to the *user* home rather than to
 * `home`.
 *
 * `home` is the active DSH profile (a profile is its own home: `~/.dsh/profiles/<name>`), so a
 * database named against it would be a different memory per profile. Memory is about the user,
 * not about which profile they opened, so the default sits one level up and every profile on the
 * machine shares it. An explicit `server.db` — relative or absolute — still overrides this.
 */
const DEFAULT_DB = '.dsh/memory/ams.sqlite3';

/**
 * The home directory to resolve relative paths against.
 *
 * @param {Record<string, string | undefined>} [env] environment to read, defaulting to `process.env`
 * @param {string} [fallback] value from `os.homedir()`, used when the override is unset
 * @returns {string} a non-empty directory path
 */
export function resolveHome(env = process.env, fallback = '') {
  const override = typeof env?.[HOME_ENV] === 'string' ? env[HOME_ENV].trim() : '';
  return override || fallback;
}

function str(value, fallback = '') {
  return typeof value === 'string' && value.trim() ? value.trim() : fallback;
}

function bool(value, fallback) {
  return typeof value === 'boolean' ? value : fallback;
}

function num(value, fallback, { min = -Infinity, max = Infinity } = {}) {
  return typeof value === 'number' && Number.isFinite(value)
    ? Math.min(max, Math.max(min, value))
    : fallback;
}

/**
 * Resolve the raw bundle config into the shape the hooks use.
 *
 * Unknown keys are ignored rather than rejected: a forward-compatible config that a newer
 * version wrote must not make an older one refuse to load, and every default below is safe.
 */
export function resolveConfig(raw, { home = '', userHome = '' } = {}) {
  const config = raw ?? {};
  const server = config.server ?? {};
  const ams = config.ams ?? {};
  const brief = config.brief ?? {};
  const turns = config.turns ?? {};
  const snapshot = config.snapshot ?? {};
  const remember = config.remember ?? {};

  const pythonPath = str(ams.pythonPath);
  return {
    enabled: bool(config.enabled, true),
    server: {
      python: str(server.python, 'python'),
      // The database is the whole configuration an AMS deployment needs; everything else has a
      // default that works. An explicit path resolves against the profile home, because that is
      // what `db: memory/x.sqlite3` in a profile means. The *default* does not: it resolves
      // against the user home, so every profile on the machine shares one memory (DEFAULT_DB).
      db: server.db ? resolvePath(str(server.db), home) : resolvePath(DEFAULT_DB, userHome || home),
      startupTimeoutMs: num(server.startupTimeoutMs, 30_000, { min: 1_000 }),
      toolCallTimeoutMs: num(server.toolCallTimeoutMs, 120_000, { min: 1_000 }),
      readWrite: bool(server.readWrite, true),
    },
    ams: {
      // Passed to the AMS child as PYTHONPATH. Explicit because an editable install into a
      // user site is invisible to a spawned interpreter that has no APPDATA or USERPROFILE,
      // and "the plugin silently does nothing" is the failure this avoids.
      pythonPath,
      // The side LLM. AMS has no defaults for these on purpose (G2: no silent fallback to the
      // session model), so an unset endpoint means the plugin starts but cannot write notes.
      llmEndpoint: str(ams.llmEndpoint, str(process.env.AMS_SIDE_LLM_ENDPOINT)),
      llmModel: str(ams.llmModel, str(process.env.AMS_SIDE_LLM_MODEL)),
      // Either the key itself or the name of an environment variable holding it, because the
      // Host scrubs credential-shaped names out of the child environment: a variable that is set
      // in the user's shell may never reach this process, while a literal in the profile does.
      llmApiKey: apiKey(ams.llmApiKey, process.env.AMS_SIDE_LLM_API_KEY),
      sessionLlmEndpoint: str(ams.sessionLlmEndpoint),
    },
    brief: {
      enabled: bool(brief.enabled, true),
      // How many recent facts and how many one-hop neighbours the brief carries. Two numbers
      // and not one budget: they bound different sections, and a shared budget would let the
      // graph half starve the recency half depending on how the memory happens to be shaped.
      limit: num(brief.limit, 5, { min: 1, max: 50 }),
      related: num(brief.related, 5, { min: 0, max: 50 }),
      timeoutMs: num(brief.timeoutMs, 20_000, { min: 500 }),
    },
    turns: {
      // On by default, unlike the checkpoint it replaces: a turn record is what makes the next
      // session able to answer "what were we doing", and an opt-in default left the memory with
      // nothing but what the user explicitly asked to keep.
      enabled: bool(turns.enabled, true),
      // The excerpt the record keeps. Both bounds matter: messages bound a chatty turn, chars
      // bound one long answer, and the record is appended to for the life of the session.
      maxMessages: num(turns.maxMessages, 8, { min: 1, max: 40 }),
      maxChars: num(turns.maxChars, 4_000, { min: 200, max: 20_000 }),
      // Deriving facts costs one side-LLM call per block. Off means "record only": the text is
      // on disk and `ingest --extract` can derive the facts later, which is the cheaper answer
      // for a deployment without a side LLM.
      extract: bool(turns.extract, true),
      // How long the *turn boundary* waits for the write. It is not the call's budget: the write
      // keeps running in the session queue after this expires, so a slow side-LLM extraction
      // costs latency here and nothing else. Small on purpose — a turn boundary the user feels as
      // a hang is worse than a record that lands a second later.
      waitMs: num(turns.waitMs, 8_000, { min: 500 }),
      // The call's own budget, which is what the side LLM gets.
      timeoutMs: num(turns.timeoutMs, 45_000, { min: 1_000 }),
    },
    snapshot: {
      enabled: bool(snapshot.enabled, true),
      // Forced, and the reason the snapshot exists: it is the copy that survives compaction.
      onCompaction: bool(snapshot.onCompaction, true),
      maxMessages: num(snapshot.maxMessages, 20, { min: 1, max: 100 }),
      maxChars: num(snapshot.maxChars, 12_000, { min: 200, max: 50_000 }),
      timeoutMs: num(snapshot.timeoutMs, 60_000, { min: 1_000 }),
    },
    remember: {
      // The write itself is the model's `memory_add` call. What this switches is the nudge that
      // tells the model to make it when the user says 记住 — without the nudge the tool exists
      // and nothing points at it.
      enabled: bool(remember.enabled, true),
    },
    project: {
      // See project.js: the default fence is one memory for the whole profile.
      id: str(config.project?.id),
      scope: str(config.project?.scope, 'global') === 'directory' ? 'directory' : 'global',
    },
    profile: {
      // The user's own description of themselves, hand-edited in the settings page. Empty means
      // "beside the database": one profile per memory, which is the shape that needs no config.
      file: resolvePath(str(config.profile?.file), home),
    },
    log: {
      toolResults: bool(config.log?.toolResults, false),
    },
  };
}

/**
 * A key, given either literally or by the name of the variable that holds it.
 *
 * `DGX_CLUSTER_API_KEY` and a literal sk-ant-… are both accepted, because the two deployment
 * shapes differ: a shell environment has the variable and not the literal, a profile file has
 * the literal and (after the Host's scrub) no inherited variable at all.
 */
function apiKey(value, fallback) {
  const raw = str(value);
  if (!raw) return str(fallback);
  // An env-var *name* is an identifier and a key is opaque, so the upper-case shape decides
  // between them and the length decides nothing: short keys are ordinary. A name that
  // resolves to nothing is left as the name, which fails loudly at the side LLM instead of
  // silently sending the variable name as a key — AMS rejects that with a 401.
  if (API_KEY_ENV_NAME.test(raw)) return str(process.env[raw], raw);
  return raw;
}

/** Absolute paths are kept; relative ones resolve against the given base directory. */
function resolvePath(value, home) {
  if (!value) return '';
  if (/^([A-Za-z]:[\\/]|\\\\|\/)/.test(value)) return value;
  return home ? `${home.replace(/[\\/]+$/, '')}/${value}` : value;
}

/**
 * Why the plugin cannot do its job, or ``null`` when it can do all of it.
 *
 * Returned rather than thrown at load: a Harness whose memory is misconfigured is still a
 * working Harness, and the reason has to survive to be read. The brief is not in this list
 * because it needs no model at all — a session with no side LLM still opens with its memory in
 * front of it, and saying otherwise would be the wrong advice.
 */
export function configProblems(config) {
  const problems = [];
  if (!config.server.python) problems.push('server.python is empty');
  if (!config.server.db) problems.push('server.db is empty');
  const writes = config.turns.enabled || config.remember.enabled;
  if (writes && !config.ams.llmEndpoint) {
    problems.push(
      'ams.llmEndpoint is unset: deriving memory from turns and 记住 both need a side LLM, so '
      + 'they are disabled (set ams.llmEndpoint/ams.llmModel, or the '
      + 'AMS_SIDE_LLM_ENDPOINT/AMS_SIDE_LLM_MODEL env vars)',
    );
  }
  if (writes && !config.ams.llmModel) {
    problems.push('ams.llmModel is unset: turn extraction and 记住 are disabled');
  }
  return problems.length ? problems : null;
}