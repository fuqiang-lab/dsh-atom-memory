/**
 * The four hooks, wired to DSH's session lifecycle.
 *
 * | trigger | DSH signal | what happens |
 * |---|---|---|
 * | 会话启动 | `agent/created` | recall the brief (active tasks, recent work, one hop, last checkpoint) and inject it |
 * | 轮次稳定 | `agent/turn-stopping` | record the turn: the human's request and what the assistant concluded |
 * | 压缩之前 | `session/event` (`compaction/start`) | copy the visible conversation synchronously, append a snapshot afterwards |
 * | 用户说「记住…」 | `user/message` (seen at `agent/pre-step`) | nudge the model to call `memory_add`, which does the write |
 *
 * Everything in this file is DSH-facing and deliberately thin. What belongs *in* a record, and
 * what a fact means, are AMS's decisions; this decides *when*, for which session, and what happens
 * when AMS is not there.
 *
 * ## Two shapes of "record this now"
 *
 * A turn record and a compaction snapshot both start with a **synchronous copy** of
 * `deriveMessages()`, because the surface can be replaced or compacted while the write is in
 * flight and the text being written about is exactly the text that would disappear. Only the write
 * itself is asynchronous, and it goes through the per-session queue.
 *
 * ## Failure policy, identical for all four
 *
 * A hook never fails the thing it is hooked to. A turn that cannot be recorded is a lost record,
 * not a lost turn; a session whose memory server is down starts without memory. Both are recorded
 * in the session's state, because the one failure mode a memory plugin cannot have is quietly
 * doing nothing.
 *
 * ## Why a per-session queue
 *
 * Timeline writes are never parallelised. A turn record, a snapshot and a 记住 can land on the same
 * session at the same moment, and two side-LLM calls racing on one SQLite database would turn a
 * slow write into a locked one. Each session gets one queue; different sessions stay independent.
 */

import { randomUUID } from 'node:crypto';

import {
  briefAlreadyVisible,
  conversationExcerpt,
  nudgeAlreadyVisible,
  rememberNudgeTarget,
  renderBrief,
  renderRememberNudge,
  shortId,
  turnExcerpt,
} from './triggers.js';
import { resolveProject } from './project.js';
import {
  AMS_TOOLS,
  READ_SERVER,
  WRITE_SERVER,
  createBridge,
  isConnected,
} from './transport.js';

/** The `source.kind` on every message this plugin injects. Never `user`. */
export const SOURCE_KIND = 'atom-memory';

/** Bound on the diagnostics one session can accumulate, newest kept. */
const MAX_ERRORS = 8;

/**
 * One message injected into a session's context.
 *
 * Shaped rather than plain text: `inject(text)` would produce a `user`-role message with no
 * identifiable source, and a `user`-role message is what the 记住 detector looks for. A brief that
 * quoted a stored instruction would then cause a nudge on every startup. Tagging the source is
 * what keeps "the human said this" and "this plugin said this" apart.
 */
export function injectedMessage(text, form, extra = {}) {
  return Object.freeze({
    id: randomUUID(),
    role: 'user',
    content: Object.freeze([Object.freeze({ type: 'text', text })]),
    source: Object.freeze({ kind: SOURCE_KIND, form, ...extra }),
  });
}

function errorText(error) {
  const message = error instanceof Error ? error.message : String(error ?? 'unknown error');
  return message.length > 400 ? `${message.slice(0, 400)}…` : message;
}

function nowIso() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
}

/**
 * One promise chain per session: every timeline write goes through it, in order.
 *
 * `settle()` waits for the queues that are running *now*. It exists because the compaction
 * listener is deliberately fire-and-forget — `session/event` listeners cannot be awaited by the
 * harness, and a compaction must not wait on a database — so nothing else can tell a caller when
 * the write it scheduled has landed.
 */
function createQueue() {
  const tails = new Map();
  function enqueue(key, task) {
    const previous = tails.get(key) ?? Promise.resolve();
    const next = previous.then(task, task);
    const settled = next.then(
      () => undefined,
      () => undefined,
    );
    tails.set(key, settled);
    settled.then(() => {
      if (tails.get(key) === settled) tails.delete(key);
    });
    return next;
  }
  /** Resolve once every queued write has finished. Tasks queued by a task are included. */
  enqueue.settle = async () => {
    // A task may enqueue another, so one pass over the tails is not enough; loop until the map
    // stops changing. Bounded so a self-enqueueing task cannot spin here forever.
    for (let pass = 0; pass < 100; pass += 1) {
      const running = [...tails.values()];
      if (running.length === 0) return;
      await Promise.all(running);
      if (![...tails.values()].some((tail) => !running.includes(tail))) {
        if (tails.size === 0) return;
      }
    }
  };
  return enqueue;
}

/** The messages entering a step, from the waterfall's decision or the proposed batch. */
function messagesOf(decision, payload) {
  const entering = decision?.kind === 'enter' ? decision.messages : payload?.messages;
  return Array.isArray(entering) ? entering : [];
}

/**
 * Install the hooks. Returns a handle with the entry points a test (or a future command) can call
 * directly, plus a snapshot of what each session has done so far.
 */
export function installHooks({ ctx, config, logger = ctx.logger }) {
  // Hooks run outside a model step, so no caller signal exists to hand down; the bridge's own
  // deadline is the cancellation, and each call below narrows it to that hook's configured
  // budget. Without a signal the harness refuses the batch before dispatching anything.
  const bridge = createBridge(ctx, { defaultTimeoutMs: config.server.toolCallTimeoutMs });
  const enqueue = createQueue();
  const sessions = new Map();
  const disposers = [];

  const warn = (message) => logger?.warn?.(`ams: ${message}`);
  const info = (message) => logger?.info?.(`ams: ${message}`);

  const stateFor = (agent) => {
    const id = String(agent?.id ?? agent?.session?.id ?? 'unknown');
    let state = sessions.get(id);
    if (!state) {
      state = {
        id,
        brief: null,
        lastRecordedTurn: 0,
        turns: 0,
        snapshots: 0,
        nudged: new Set(),
        errors: [],
      };
      sessions.set(id, state);
    }
    return state;
  };

  const record = (state, stage, error) => {
    const entry = { at: nowIso(), stage, message: errorText(error) };
    state.errors.push(entry);
    if (state.errors.length > MAX_ERRORS) state.errors.shift();
    warn(`${stage}: ${entry.message}`);
  };

  /** The project fence for one agent. AMS's fence is the id, so it is resolved once here. */
  const projectFor = (agent) => {
    const session = agent?.session;
    const directory = session?.header?.cwd ?? '';
    return resolveProject({
      configured: config.project.id,
      scope: config.project.scope,
      directory,
    });
  };

  /** The messages the model currently sees for this agent's session. */
  const visibleMessages = (agent) => {
    try {
      const derived = agent?.session?.deriveMessages?.();
      if (Array.isArray(derived)) return derived;
    } catch {
      // A session whose projection is being replaced (compaction) may refuse to derive; the
      // hook then has nothing to say about it, which is the honest answer.
    }
    return [];
  };

  const readReady = () => isConnected(ctx.mcpManager, READ_SERVER);
  const writeReady = () => config.server.readWrite && isConnected(ctx.mcpManager, WRITE_SERVER);

  /** Inject one message, never throwing: a message that cannot be delivered is a lost message. */
  const inject = (agent, text, form, extra = {}) => {
    try {
      agent?.inject?.(injectedMessage(text, form, extra));
      return true;
    } catch (error) {
      record(stateFor(agent), `inject (${form})`, error);
      return false;
    }
  };

  // ------------------------------------------------------------------ brief

  /**
   * Build and inject the startup brief.
   *
   * Started from `agent/created` and awaited by the first admitted step: `agent.inject` lands in
   * the next admitted step either way, so doing the recall inside creation would only make
   * creation wait for a database round trip on the path the user is watching. Starting it at
   * creation and awaiting it at the first step gives the trigger the table asks for without
   * putting a query on the user-visible path.
   *
   * One brief per session, and none at all when one is already in the history: a resumed session
   * re-runs `agent/created`, and a second identical brief is context the model pays for twice.
   */
  const deliverBrief = async (agent) => {
    const state = stateFor(agent);
    if (!config.brief.enabled) return '';
    if (!readReady()) {
      record(state, 'brief', 'the read-only memory server is not connected');
      return '';
    }
    if (briefAlreadyVisible(visibleMessages(agent))) {
      info(`brief already in ${shortId(state.id)}: not injected again`);
      return '';
    }

    const project = projectFor(agent);
    try {
      const brief = await bridge.call(
        READ_SERVER,
        AMS_TOOLS.brief,
        { project, recent: config.brief.limit, related: config.brief.related },
        { timeoutMs: config.brief.timeoutMs },
      );
      const text = renderBrief({ project, brief, at: nowIso() });
      if (!text) {
        info(`no brief for ${shortId(state.id)}: memory has nothing for "${project}"`);
        return '';
      }
      inject(agent, text, 'brief');
      info(
        `brief injected for ${shortId(state.id)} (${project}): `
          + `${brief?.counts?.blocked ?? 0} blocked, ${brief?.counts?.ready ?? 0} ready, `
          + `${brief?.counts?.recent ?? 0} recent, ${brief?.counts?.related ?? 0} related`
          + (brief?.checkpoint ? ', 1 checkpoint' : ''),
      );
      return text;
    } catch (error) {
      record(state, 'brief', error);
      return '';
    }
  };

  /** Start the brief once per session and hand back the same promise to every caller. */
  const startBrief = (agent) => {
    const state = stateFor(agent);
    if (!state.brief) state.brief = deliverBrief(agent);
    return state.brief;
  };

  // ------------------------------------------------------------------ turns

  /**
   * Record one settled turn.
   *
   * ``messages`` is the copy the caller took synchronously at the boundary. The turn's own text is
   * selected here — last human request onwards, no tool calls, no reasoning — because the plugin
   * is the only thing that can tell a human message from its own injected ones.
   *
   * Idempotent on the turn number: AMS matches the marker in the record file, so a retry or a
   * re-run in a new process writes nothing twice.
   */
  const recordTurn = async (agent, { messages, turn }) => {
    const state = stateFor(agent);
    if (!config.turns.enabled) return { written: false, why: 'disabled' };
    if (!writeReady()) return { written: false, why: 'the write server is not connected' };

    const excerpt = turnExcerpt(messages, {
      maxMessages: config.turns.maxMessages,
      maxChars: config.turns.maxChars,
    });
    if (!excerpt.length) return { written: false, why: 'the turn held no conversation text' };

    const project = projectFor(agent);
    const sessionId = String(agent?.id ?? '');
    try {
      const stored = await bridge.call(
        WRITE_SERVER,
        AMS_TOOLS.turn,
        {
          project,
          session_id: sessionId,
          turn,
          messages: excerpt,
          at: nowIso(),
          extract: config.turns.extract,
        },
        { timeoutMs: config.turns.timeoutMs },
      );
      state.turns += 1;
      state.lastRecordedTurn = turn;
      info(
        `turn ${turn} recorded for ${shortId(sessionId)}: `
          + `${stored?.blocks?.length ?? 0} block(s), ${stored?.stored ?? 0} fact(s)`
          + (stored?.error ? `, extraction failed: ${stored.error}` : ''),
      );
      return { written: true, ...stored };
    } catch (error) {
      record(state, `turn ${turn}`, error);
      return { written: false, why: errorText(error) };
    }
  };

  // -------------------------------------------------------------- snapshot

  /**
   * Append the pre-compaction snapshot.
   *
   * The copy happened before this was called, for the reason in the file header: a compaction
   * replaces the surface immediately after `compaction/start`, so the text has to be taken while it
   * still exists.
   */
  const recordSnapshot = async (agent, { messages, reason }) => {
    const state = stateFor(agent);
    if (!config.snapshot.enabled) return { written: false, why: 'disabled' };
    if (!writeReady()) return { written: false, why: 'the write server is not connected' };

    const excerpt = conversationExcerpt(messages, {
      maxMessages: config.snapshot.maxMessages,
      maxChars: config.snapshot.maxChars,
    });
    if (!excerpt.length) return { written: false, why: 'the visible conversation held no text' };

    const project = projectFor(agent);
    const sessionId = String(agent?.id ?? '');
    try {
      const stored = await bridge.call(
        WRITE_SERVER,
        AMS_TOOLS.snapshot,
        { project, session_id: sessionId, reason, messages: excerpt, at: nowIso() },
        { timeoutMs: config.snapshot.timeoutMs },
      );
      state.snapshots += 1;
      info(
        `snapshot ${reason} for ${shortId(sessionId)}: ${stored?.blocks?.length ?? 0} block(s) `
          + `in ${stored?.file_path ?? '?'}, `
          // AMS re-induces the L4 views on this call; reporting it is what makes an empty
          // `views` list visible as "nothing recurred yet" rather than as "never ran".
          + `${stored?.views?.consolidated ?? 0} view(s)`
          + (stored?.views?.error ? ` (induction failed: ${stored.views.error})` : ''),
      );
      return { written: true, ...stored };
    } catch (error) {
      record(state, `snapshot (${reason})`, error);
      return { written: false, why: errorText(error) };
    }
  };

  // --------------------------------------------------------------- remember

  /**
   * Point the model at `memory_add` when the user asked for something to be remembered.
   *
   * The write is deliberately not done here. `memory_add` is a model-facing tool: the model owns
   * the wording, the harness shows the user the result, and AMS keeps the attribution — a hook that
   * wrote instead would be a second, invisible author of the same memory.
   *
   * The nudge is idempotent per message and is never re-sent for an instruction already nudged, so
   * a session restored from history does not accumulate one nudge per startup.
   */
  const nudgeRemember = (agent, messages) => {
    const state = stateFor(agent);
    if (!config.remember.enabled) return { nudged: false, why: 'disabled' };

    const target = rememberNudgeTarget(messages);
    if (!target) return { nudged: false, why: 'no instruction' };
    if (state.nudged.has(target.messageId) || nudgeAlreadyVisible(messages, target.messageId)) {
      return { nudged: false, why: 'already nudged' };
    }

    state.nudged.add(target.messageId);
    const delivered = inject(agent, renderRememberNudge(target.instruction, target.messageId), 'remember', {
      forMessage: target.messageId,
    });
    if (delivered) info(`记住 at ${shortId(state.id)}: asked the model to call memory_add`);
    return { nudged: delivered, instruction: target.instruction };
  };

  // ---------------------------------------------------------- registrations

  disposers.push(
    ctx.on('agent/created', (payload = {}) => {
      // Nothing is awaited here on purpose: creation is on the path the user is watching, and the
      // brief has until the first step to arrive. A payload without an agent is possible; the
      // first step then starts the brief instead.
      const agent = payload.agent;
      if (agent?.id) void startBrief(agent);
    }),
  );

  disposers.push(
    ctx.on('agent/pre-step', async (payload, next) => {
      const decision = await next();
      if (decision?.kind !== 'enter') return decision;
      const agent = payload?.agent;
      if (!agent) return decision;
      const turn = Number(payload?.turn ?? 0);
      const entering = messagesOf(decision, payload);

      // The brief first: the messages entering this step are the ones it belongs in.
      await startBrief(agent);
      try {
        const history = entering.length ? entering : visibleMessages(agent);
        nudgeRemember(agent, history);
      } catch (error) {
        record(stateFor(agent), 'pre-step', error);
      }
      return decision;
    }),
  );

  disposers.push(
    ctx.on('agent/turn-stopping', async (payload = {}) => {
      if (!config.turns.enabled) return;
      const agent = payload.agent ?? ctx.agents?.currentInitiator?.();
      if (!agent || payload.signal?.aborted) return;
      const turn = Number(payload.turn ?? 0);
      // Copy now, write later: the surface may change while the write is in flight, and this
      // turn's text is exactly what the next session will be missing.
      const messages = visibleMessages(agent);
      // Awaited with a short budget rather than fire-and-forget: the record must be on disk before
      // the next turn overwrites the surface, but a side-LLM extraction must not make the boundary
      // wait for it. ``withDeadline`` gives up waiting, not the write.
      await enqueue(String(agent.id), () =>
        withDeadline(recordTurn(agent, { messages, turn }), config.turns.waitMs, 'timed out'),
      );
    }),
  );

  /**
   * ``session/event`` for the compaction boundary.
   *
   * `compaction/start` is appended before the summariser runs, and the surface still holds the span
   * it is about to replace — so this copies the text synchronously and only the write is
   * asynchronous. `session/flush` is the other candidate; it is the durability checkpoint and fires
   * for reasons that are not compaction, which would make a forced write happen on every flush.
   */
  disposers.push(
    ctx.on('session/event', (session, event) => {
      if (!config.snapshot.enabled || !config.snapshot.onCompaction) return;
      if (event?.type !== 'compaction/start') return;
      const agent = agentForSession(session);
      if (!agent) return;
      const state = stateFor(agent);
      if (!writeReady()) {
        record(state, 'snapshot (compaction)', 'the write server is not connected');
        return;
      }
      const messages = visibleMessages(agent);
      void enqueue(String(agent.id), () =>
        withDeadline(
          recordSnapshot(agent, { messages, reason: 'compaction' }),
          config.snapshot.timeoutMs,
          'timed out',
        ),
      );
    }),
  );

  /** The live agent that owns a session, if any. */
  function agentForSession(session) {
    try {
      const found = ctx.agents?.get?.(session?.id ?? '');
      if (found) return found;
    } catch {
      // Not every composition routes agents through a registry; fall through.
    }
    for (const [id, state] of sessions) {
      if (id === session?.id) return { id, session, inject: undefined };
    }
    return null;
  }

  return {
    startBrief,
    deliverBrief,
    recordTurn,
    recordSnapshot,
    nudgeRemember,
    /** What each session has done so far; for a status surface and for tests. */
    snapshot() {
      return [...sessions.values()].map((state) => ({
        id: state.id,
        briefDelivered: Boolean(state.brief),
        lastRecordedTurn: state.lastRecordedTurn,
        turns: state.turns,
        snapshots: state.snapshots,
        nudged: state.nudged.size,
        errors: [...state.errors],
      }));
    },
    /** Wait until every queued write for every session has finished; for tests and shutdown. */
    settle: () => enqueue.settle(),
    dispose() {
      for (const dispose of disposers.splice(0)) {
        try {
          dispose();
        } catch {
          // A listener that is already gone is not worth failing an unload over.
        }
      }
      sessions.clear();
    },
  };
}

/**
 * Await a write, but not forever.
 *
 * ``Promise.race`` abandons the *waiting*, never the work: the queued write keeps running and
 * still lands on disk. That is the shape a turn boundary needs — it should not feel slow because a
 * side LLM is thinking, and it should not lose the record because it stopped waiting.
 */
async function withDeadline(promise, timeoutMs, why) {
  let timer;
  const deadline = new Promise((resolve) => {
    timer = setTimeout(() => resolve({ written: false, why }), timeoutMs);
    timer.unref?.();
  });
  try {
    return await Promise.race([promise, deadline]);
  } finally {
    clearTimeout(timer);
  }
}
