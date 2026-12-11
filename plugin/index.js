/**
 * dsh-atom-memory — the DSH half of the AMS memory system.
 *
 * Three hooks, one rule each:
 *
 *   session start  → the brief: active tasks, recent work, one hop, last checkpoint
 *   turn settling  → the turn: the human's request and the assistant's conclusion
 *   compaction     → a snapshot of the visible conversation before it is replaced
 *   「记住…」      → nudge the model to call `memory_add`, which stores the facts
 *
 * AMS is a separate process reached over MCP. This plugin owns *when*; AMS owns *what*, which
 * is why nothing here composes a fact, picks a citation or talks to a model.
 *
 * ## Two surfaces, one of which the model ever sees
 *
 * The MCP servers are a harness-side interface. Their tools speak AMS's vocabulary -- projects,
 * fences, tombstones, edges, coverage -- which is what makes the memory auditable and what would
 * make a model reason about storage instead of the user. So they are masked from every agent
 * (`ctx.tools.restrict()` in `src/memory-tools.js`) and the model is given four tools instead:
 * `memory_read`, `memory_search`, `memory_add`, `memory_lookup`. Those are ordinary DSH tools;
 * they translate to the MCP calls and describe the behaviour, never the implementation.
 *
 * Neither MCP server is fatal: a Harness whose memory is down is still a working Harness, and
 * each hook degrades to "no memory" with a recorded reason.
 */

import { randomBytes } from 'node:crypto';
import { homedir } from 'node:os';

import { configProblems, resolveConfig, resolveHome } from './src/config.js';
import { installHooks } from './src/hooks.js';
import { installMemoryTools } from './src/memory-tools.js';
import { resolveProject } from './src/project.js';
import { resolveProfilePath } from './src/profile.js';
import { installProfileTool } from './src/profile-tool.js';
import { createHostApi } from './src/settings-api.js';
import { registerSettingsRoute } from './src/settings-route.js';
import { READ_SERVER, WRITE_SERVER, createBridge, serverEntries, serverState } from './src/transport.js';

export const name = 'dsh-atom-memory';

/**
 * `mcpManager` mounts the two AMS servers; `tools` is how the hooks call them; `agents` is how
 * a `session/event` finds the agent that owns the session; `systemPrompt` carries the two prompt
 * sections (the memory guidance and the user profile); `webServer` carries the settings route the
 * Client half talks to; `configEditor` is the only supported way to persist a settings-page
 * change back into this plugin's profile row.
 *
 * Cordis declares dependencies as required-only (`inject` is a name list, or a name→intercept
 * map), and reading an undeclared Service *throws* instead of yielding `undefined`: the load
 * fails with `cannot get property "systemPrompt" without inject`, and the host exits. So a
 * service this plugin reads but does not list here is not a degraded feature, it is a plugin that
 * cannot be enabled at all -- which is what 0.2.0 shipped.
 *
 * `registerSettingsRoute` still tolerates a web server that registers nothing, and a composition
 * that has none fails here rather than half-loading with a settings page that can never answer.
 * `test/inject.test.mjs` fails on a read that is missing from this list.
 */
export const inject = ['mcpManager', 'tools', 'agents', 'systemPrompt', 'webServer', 'configEditor'];

function errorText(error) {
  return error instanceof Error ? error.message : String(error ?? 'unknown error');
}

/**
 * @param {import('@deepseek-ai/cordis').Context} ctx
 * @param {object} rawConfig the bundle row's config
 * @returns {() => object} a status reader, for a settings surface or a `dsh` command
 */
export function apply(ctx, rawConfig) {
  const logger = ctx.logger ?? console;
  // Resolved once: reading the environment at each site could disagree with itself if a
  // caller changed it between the config and the profile, and the two must name one tree.
  //
  // Two bases, because DSH has two homes. `home` is where DSH keeps this *profile*, and is what
  // relative config paths mean. `userHome` is the account's home, which is what the *default*
  // memory path is keyed to: every profile must see the same memory, and a memory inside a
  // profile is a memory the other profiles cannot reach. `DSH_HOME` overrides the profile home
  // only — it is already the profile override — so the user home is `homedir()` unless a test
  // or a portable install wired both to the same place.
  const userHome = homedir();
  const home = resolveHome(process.env, userHome);
  const config = resolveConfig(rawConfig, { home, userHome });
  if (!config.enabled) {
    logger.info?.('ams: disabled by config');
    return () => ({ enabled: false });
  }

  for (const problem of configProblems(config) ?? []) logger.warn?.(`ams: ${problem}`);

  // A write whose side LLM is missing would fail on every 记住 and attempt an extraction on
  // every turn, so the derivation is turned off here — once, with the reason — instead of being
  // retried every turn. The turn *records* still happen: they need no model, and the text they
  // keep is what `ams ingest --extract` derives from later.
  if (!(config.ams.llmEndpoint && config.ams.llmModel)) {
    config.remember.enabled = false;
    config.turns.extract = false;
  }

  const entries = serverEntries(config);
  try {
    ctx.mcpManager.register(READ_SERVER, entries.read);
    if (config.server.readWrite) ctx.mcpManager.register(WRITE_SERVER, entries.write);
  } catch (error) {
    // A collision with a configured server of the same name is a deployment mistake worth
    // naming; the plugin stays loaded so the message is visible instead of a silent no-op.
    logger.warn?.(`ams: could not register the memory servers: ${errorText(error)}`);
    return () => ({ enabled: true, registered: false, error: errorText(error) });
  }

  const hooks = installHooks({ ctx, config, logger });
  ctx.effect(() => () => {
    // The MCP registrations are effects of this plugin's own fiber and unwind with it; the
    // hooks' listeners are not effects, so they are dropped explicitly.
    hooks.dispose();
  }, 'dsh-atom-memory: hook lifetime');

  const profilePath = resolveProfilePath({
    configured: config.profile.file,
    dbPath: config.server.db,
    home,
  });

  logger.info?.(
    `ams: memory at ${config.server.db}, project fence "${config.project.id || config.project.scope}" `
      + `(brief ${onOff(config.brief.enabled)}, turns ${config.turns.enabled ? (config.turns.extract ? 'recorded+extracted' : 'recorded only') : 'off'}, `
      + `snapshot ${onOff(config.snapshot.enabled)}, 记住 ${onOff(config.remember.enabled)}), `
      + `records beside the database, user profile at ${profilePath}`,
  );

  // The user profile tool is registered asynchronously because `@deepseek-ai/dsh-tools` is
  // resolved at load rather than imported: the plugin must keep working (minus this tool) in a
  // composition that does not provide it.
  let disposeProfileTool = () => {};
  installProfileTool({ ctx, logger, profilePath })
    .then((dispose) => {
      disposeProfileTool = dispose;
    })
    .catch((error) => logger.warn?.(`ams: user profile tool unavailable: ${errorText(error)}`));
  ctx.effect(() => () => {
    disposeProfileTool();
  }, 'dsh-atom-memory: user profile tool lifetime');

  // The model's entire memory surface: four tools that speak its language, and a mask that
  // hides the MCP tools underneath. The mask is what keeps the model's picture of memory at
  // "I have one, I can read and write it" instead of AMS's vocabulary of fences, tombstones and
  // coverage. It is installed per agent because `restrict()` also governs `ctx.tools.execute`,
  // which the plugin's own hooks call.
  const modelBridge = createBridge(ctx, {
    log: (message) => logger.info?.(message),
    defaultTimeoutMs: config.server.toolCallTimeoutMs,
  });
  const agentFor = () => ctx.agents?.currentInitiator?.() ?? null;
  const memoryTools = installMemoryTools({
    ctx,
    logger,
    servers: [READ_SERVER, WRITE_SERVER],
    tools: {
      bridge: modelBridge,
      projectFor: () => resolveProject({
        configured: config.project.id,
        scope: config.project.scope,
        directory: agentFor()?.session?.header?.cwd ?? '',
      }),
      sessionFor: () => {
        const agent = agentFor();
        return { sessionId: String(agent?.id ?? agent?.session?.id ?? '') };
      },
    },
  });
  ctx.effect(() => () => memoryTools.dispose(), 'dsh-atom-memory: model tool lifetime');

  /** What this plugin is doing, and what each session has done so far. */
  const status = () => ({
    enabled: true,
    registered: true,
    db: config.server.db,
    project: config.project.id || `(${config.project.scope})`,
    profile: profilePath,
    servers: {
      [READ_SERVER]: serverState(ctx.mcpManager, READ_SERVER),
      [WRITE_SERVER]: config.server.readWrite ? serverState(ctx.mcpManager, WRITE_SERVER) : 'not registered',
    },
    sessions: hooks.snapshot(),
  });

  // The settings page reaches these methods over the plugin's own loopback route, registered just
  // below. The map is rebuilt for every activation, so a reload can never leave the page talking
  // to a handler that closed over a config nobody holds any more.
  const settingsApi = createHostApi({ ctx, config, logger, profilePath, status });

  // Unguessable per-activation path segment: a page that learns it also had to be told by this
  // fiber, so the route stops answering the moment the plugin reloads or stops.
  const routeToken = randomBytes(16).toString('hex');
  const disposeRoute = registerSettingsRoute({ ctx, handlers: settingsApi, logger, token: routeToken });
  ctx.effect(() => () => {
    disposeRoute();
  }, 'dsh-atom-memory: settings route lifetime');

  // A service, when this composition provides services: a settings page or a command can read
  // the same status without reaching into the plugin's closures.
  try {
    ctx.provide?.('amsMemory', {
      status,
      hooks,
      config,
      profilePath,
      settingsApi,
      // Where the Client half should send its requests. The page only needs the path — it shares
      // the web server's origin — but publishing the whole descriptor keeps the token in one place.
      settingsRoute: { path: `/plugin/dsh-atom-memory/${routeToken}`, token: routeToken },
    });
  } catch (error) {
    logger.warn?.(`ams: could not publish the amsMemory service: ${errorText(error)}`);
  }
  return status;
}

function onOff(value) {
  return value ? 'on' : 'off';
}

export { configProblems, resolveConfig, installHooks, serverEntries, registerSettingsRoute };