/**
 * The two AMS MCP servers this plugin mounts, and the tool calls it makes against them.
 *
 * ## Two servers, not one
 *
 * AMS treats write access as a startup switch (`--allow-write`), and a server that can erase
 * memory must not be reachable merely because the agent needs to read it. So:
 *
 * | namespace | tools | who calls them |
 * |---|---|---|
 * | `ams` (`mcp__ams__memory_recall`, …) | the read surface | the plugin only |
 * | `ams_writer` (`mcp__ams_writer__hook_…`) | `hook_remember`, `hook_checkpoint` only | the plugin only |
 *
 * "The plugin only" is load-bearing, not a description. These servers are a harness-side
 * interface: they exist so hooks written in JavaScript can reach a memory written in Python.
 * Their vocabulary -- projects, fences, tombstones, edges, coverage -- is an operator's, and
 * putting it in front of a model asks the model to reason about the storage instead of the user.
 * The model therefore never sees them: `installMemoryTools` masks every `mcp__ams__*` and
 * `mcp__ams_writer__*` name with `ctx.tools.restrict()` on the agent's own scope, and offers four
 * plain tools (`memory_read`, `memory_search`, `memory_add`, `memory_lookup`) that translate to
 * these calls. The mask is on the agent and not on the root because `restrict()` governs
 * `ctx.tools.execute` too, which is the path this module itself uses.
 *
 * The writer is narrowed with `--tools`. AMS refuses an unknown tool name at startup, so the
 * narrowing cannot silently drop a capability the plugin needs: a typo is a failed connection
 * with a named reason, not a hook that quietly stops writing.
 *
 * ## Why the hooks go through the tool registry
 *
 * `ctx.tools.execute` is how MCP tools are actually invoked here; there is no second path, and
 * inventing one would mean re-implementing the transport, the naming contract and the
 * cancellation semantics of the client that already holds the connection.
 */

import { randomUUID } from 'node:crypto';

/** The MCP server names. `[A-Za-z0-9_-]{1,32}`; two servers may not share one. */
export const READ_SERVER = 'ams';
export const WRITE_SERVER = 'ams_writer';

/** AMS tool names, by the role they play for this plugin. */
export const AMS_TOOLS = Object.freeze({
  recall: 'memory_recall',
  nextStep: 'memory_next_step',
  remember: 'hook_remember',
  checkpoint: 'hook_checkpoint',
});

/** The two hook writes, as AMS declares them; AMS refuses any other name at startup. */
export const WRITER_TOOLS = Object.freeze([AMS_TOOLS.remember, AMS_TOOLS.checkpoint]);

/** The registry name of one AMS tool on one server. Not model-facing: see the header. */
export function toolName(server, tool) {
  return `mcp__${server}__${tool}`;
}

/**
 * The stdio entry for one AMS server.
 *
 * `PYTHONPATH` and the LLM variables are passed explicitly. The MCP client spawns children
 * from a scrubbed parent environment — credential-shaped names and `DSH_*` are dropped — so an
 * inherited `AMS_SIDE_LLM_*` would vanish and every write would fail with "the side LLM has no
 * default". An explicit entry survives the scrub because explicit env merges after it.
 *
 * `DSH_AMS_SESSION_LLM_ENDPOINT` is the one exception, and it is deliberate: DSH strips
 * `DSH_*` names from children, so this variable cannot reach AMS by inheritance. If the user
 * wants AMS's isolation check to run they must set it in `ams.sessionLlmEndpoint`, which is
 * passed as a plain config field.
 */
export function serverEntries(config) {
  const base = {
    transport: 'stdio',
    command: config.server.python,
    args: [
      '-m',
      'ams.mcp_server',
      '--db',
      config.server.db,
      '--log-level',
      'WARNING',
    ],
    startupTimeoutMs: config.server.startupTimeoutMs,
    toolCallTimeoutMs: config.server.toolCallTimeoutMs,
    reconnect: { enabled: true, maxAttempts: 30 },
    failOnStartupError: false,
  };
  const env = { PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1' };
  if (config.ams.pythonPath) env.PYTHONPATH = config.ams.pythonPath;
  if (config.ams.llmEndpoint) env.AMS_SIDE_LLM_ENDPOINT = config.ams.llmEndpoint;
  if (config.ams.llmModel) env.AMS_SIDE_LLM_MODEL = config.ams.llmModel;
  if (config.ams.llmApiKey) env.AMS_SIDE_LLM_API_KEY = config.ams.llmApiKey;
  // Not a `DSH_` or credential-shaped name, so it does reach AMS; only set when configured.
  if (config.ams.sessionLlmEndpoint) env.AMS_SESSION_LLM_ENDPOINT = config.ams.sessionLlmEndpoint;

  const read = { ...base, env };
  const write = {
    ...base,
    env,
    args: [...base.args, '--allow-write', '--tools', WRITER_TOOLS.join(',')],
  };
  return { read, write };
}

/**
 * The JSON value of a DSH tool result.
 *
 * DSH's canonical value for an MCP tool *is* the MCP result — `{ content, structuredContent }` —
 * and it surfaces in three places depending on the layer that reads it: as `value` (canonical),
 * as `structuredContent` (already unwrapped), or as loose `content` blocks. A reader that took
 * `value` at face value would hand AMS's `content` array to a hook expecting `facts`, so the
 * wrapper is unwrapped once before the payload is returned.
 */
export function unwrapToolValue(call) {
  if (!call) return null;
  if (call.value !== undefined) {
    const value = call.value;
    // The canonical value may *be* the MCP result; recurse so both shapes end up as the payload.
    if (value && typeof value === 'object' && !Array.isArray(value)
      && ('structuredContent' in value || 'content' in value) && !('facts' in value)) {
      return unwrapToolValue(value);
    }
    return value;
  }
  if (call.structuredContent !== undefined) return call.structuredContent;
  const blocks = call.content;
  if (!Array.isArray(blocks)) return null;
  const text = blocks
    .filter((block) => block && block.type === 'text' && typeof block.text === 'string')
    .map((block) => block.text)
    .join('');
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

/**
 * Call one AMS tool and return its payload.
 *
 * The result is parsed offline: the shapes here are what AMS's own tests pin, and a parse
 * failure that only happened after the call succeeded (an `isError` result, a truncated frame)
 * has to be reported as a tool failure rather than as an empty answer.
 *
 * ## The signal is not optional, and leaving it out is silent
 *
 * `ToolExecutionInput.signal` is DSH's *required* caller-owned cancellation: the batch scheduler
 * reads `signal.aborted` before it dispatches anything. A call that omits it therefore throws a
 * `TypeError` inside `tools.execute()`, and the harness reports that to its caller through
 * {@link ToolBatchExecutionError} as the opaque message "Tool batch execution failed" -- not as
 * "memory is broken". Every hook catches that, records it, and carries on; the session starts
 * without a brief, 记住 stores nothing, and the four model tools answer with that message. The
 * database stays empty while the plugin looks perfectly healthy, which is the one failure mode a
 * memory plugin cannot have.
 *
 * So a signal is always supplied. Whose it is depends on the caller: a model tool hands down the
 * step's own signal, which the harness aborts at that tool's `timeoutMs`, so no deadline of ours
 * may undercut it; a hook has no caller and gets `AbortSignal.timeout` for the budget below. An
 * explicit per-call `timeoutMs` composes with a caller signal, so a hook that wants both gets
 * both, and neither a hung AMS nor a cancelled turn can leave a call running.
 *
 * @param {object} ctx the plugin context, whose `tools.execute` carries the batch
 * @param {object} [options]
 * @param {(message: string) => void} [options.log] diagnostic sink, unused for now
 * @param {number} [options.defaultTimeoutMs] budget for callers that have no signal of their own
 */
export function createBridge(ctx, { log = () => {}, defaultTimeoutMs = 120_000 } = {}) {
  const call = async (server, tool, args, { signal, timeoutMs } = {}) => {
    const name = toolName(server, tool);
    const budget = Number(timeoutMs) > 0 ? Number(timeoutMs) : defaultTimeoutMs;
    // A caller signal already carries the caller's timeout; our own deadline is only needed when
    // there is no caller, or when the caller asked for a tighter one explicitly.
    const deadline = signal !== undefined && timeoutMs === undefined ? undefined : AbortSignal.timeout(budget);
    // `AbortSignal.any` exists in every Node this bundle supports (engines: ^22.19 || >=24).
    const cancellation = signal === undefined
      ? deadline
      : deadline === undefined ? signal : AbortSignal.any([signal, deadline]);
    // A *model-shaped* call block, not just a name: the scheduler parses `arguments` as the raw
    // JSON string a model produced, and correlates results by `id`. The object-arguments form
    // happens to survive `parseArguments` (it falls back to the raw value), but it is not the
    // contract, and a stricter executor would reject it.
    const block = {
      type: 'tool-call',
      id: randomUUID(),
      name,
      arguments: JSON.stringify(args ?? {}),
    };
    let result;
    try {
      result = await ctx.tools.execute({ calls: [block], signal: cancellation });
    } catch (error) {
      // A deadline we imposed is not a batch failure the caller should have to decode; a caller
      // cancellation is, because the caller already knows it cancelled.
      if (deadline?.aborted && !signal?.aborted) {
        throw new Error(`${name}: no answer within ${budget} ms`);
      }
      throw error;
    }
    const entry = findCallEntry(result, name);
    if (!entry) {
      // A batch aborted on our deadline commits no result for its skipped calls; that is a
      // timeout, not a dispatcher bug, and saying so is what keeps the next reader from
      // chasing the transport.
      if (deadline?.aborted && !signal?.aborted) {
        throw new Error(`${name}: no answer within ${budget} ms`);
      }
      throw new Error(`${name}: the tool dispatcher returned no result`);
    }
    if (entry.isError) {
      const payload = unwrapToolValue(entry);
      const detail = typeof payload === 'string' ? payload : JSON.stringify(payload);
      throw new Error(`${name}: ${detail ?? 'the tool reported an error'}`);
    }
    const payload = unwrapToolValue(entry);
    if (payload === null) throw new Error(`${name}: the tool returned no payload`);
    return payload;
  };

  return { call };
}

/**
 * Find the result for one call inside a dispatch result.
 *
 * `ctx.tools.execute` answers with `{ calls: [...] }` in call order; a single call is also
 * accepted as a bare entry so a future shape change does not silently turn every hook into a
 * "no result" failure.
 */
function findCallEntry(result, name) {
  const calls = Array.isArray(result?.calls) ? result.calls : Array.isArray(result) ? result : null;
  if (!calls) return result && typeof result === 'object' && 'content' in result ? result : null;
  return (
    calls.find((entry) => entry && (entry.name === name || entry.toolName === name))
    ?? calls[0]
    ?? null
  );
}

/** What the manager says about one server right now: `connected`, `failed`, `connecting`… */
export function serverState(manager, name) {
  try {
    const view = (manager.list?.() ?? []).find((entry) => entry?.name === name);
    return view?.status?.state ?? view?.status?.kind ?? 'absent';
  } catch {
    return 'unknown';
  }
}

/** Is the server usable for a call right now? */
export function isConnected(manager, name) {
  return serverState(manager, name) === 'connected';
}