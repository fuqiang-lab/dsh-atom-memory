/**
 * The three hooks, wired to DSH's events.
 *
 * | trigger | DSH signal | what happens |
 * |---|---|---|
 * | 会话启动 | `agent/created` | recall + next step -> one framed brief, injected on the first step |
 * | 轮次稳定 / 压缩之前 | `agent/turn-stopping`, `session/event` (`compaction/start`) | a snapshot of the span is written as a checkpoint |
 * | 用户说「记住…」 | `agent/pre-step` | the instruction goes to AMS, which extracts and stores it |
 *
 * Everything in this file is DSH-facing and deliberately thin. What belongs *in* the note, and
 * what a fact means, are AMS's decisions; this decides *when*, for which session, and what
 * happens when AMS is not there.
 *
 * ## Failure policy, identical for all three
 *
 * A hook never fails the thing it is hooked to. A turn that cannot checkpoint is a lost note,
 * not a lost turn; a session whose memory server is down starts without memory. Both are
 * recorded, because the one failure mode a memory plugin cannot have is quietly doing nothing.
 *
 * ## Why a per-session queue
 *
 * Timeline writes are never parallelised. A checkpoint and a 记住 can land on the same session
 * at the same moment, and two side-LLM calls racing on one SQLite database would turn a slow
 * write into a locked one. Each session gets one queue; different sessions stay independent.
 */

import { randomUUID } from 'node:crypto';

import {
  checkpointSignature,
  rememberConfirmation,
  rememberInstructions,
  renderBrief,
  renderCheckpoint,
  shouldCheckpoint,
  shortId,
  summarise,
  transcriptTail,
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

/** How many of the newest messages are scanned for instructions on each step. */
const SCAN_WINDOW = 24;

/** Bound on the diagnostics one session can accumulate, newest kept. */
const MAX_ERRORS = 8;

/**
 * One message injected into a session's context.
 *
 * Shaped rather than plain text: `inject(text)` would produce a `user`-role message with no
 * identifiable source, and a `user`-role message is what the 记住 scanner looks for. A brief
 * that quoted a stored instruction would then be written back to memory on every startup.
 * Tagging the source is what keeps "the human said this" and "this plugin said this" apart.
 */
export function injectedMessage(text, form) {
  return Object.freeze({
    id: randomUUID(),
    role: 'user',
    content: Object.freeze([Object.freeze({ type: 'text', text })]),
    source: Object.freeze({ kind: SOURCE_KIND, form }),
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
 * Install the hooks. Returns a handle with the two entry points a test (or a future command)
 * can call directly, plus a snapshot of what each session has done so far.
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
        briefDelivered: false,
        lastCheckpointTurn: 0,
        checkpoints: 0,
        remembered: new Set(),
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
  const writeReady = () =>
    config.server.readWrite && isConnected(ctx.mcpManager, WRITE_SERVER);

  /** Inject one message, never throwing: a brief that cannot be delivered is a lost brief. */
  const inject = (agent, text, form) => {
    try {
      agent?.inject?.(injectedMessage(text, form));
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
   * Delivered on the first admitted step rather than at creation: `agent.inject` lands in the
   * next admitted step either way, but doing the recall inside `agent/created` would make
   * session creation wait for a database round trip, and creation is on the path the user sees.
   */
  const deliverBrief = async (agent) => {
    const state = stateFor(agent);
    if (state.briefDelivered) return '';
    state.briefDelivered = true;
    if (!config.brief.enabled) return '';
    if (!readReady()) {
      record(state, 'brief', 'the read-only memory server is not connected');
      return '';
    }

    const project = projectFor(agent);
    try {
      const query = config.brief.query || '当前活跃任务、近期进展与未完成的事项';
      const budget = { timeoutMs: config.brief.timeoutMs };
      const [recall, nextStep] = await Promise.all([
        bridge.call(READ_SERVER, AMS_TOOLS.recall, {
          query,
          project,
          limit: config.brief.limit,
          tokens: config.brief.tokens,
        }, budget),
        bridge.call(READ_SERVER, AMS_TOOLS.nextStep, { project }, budget),
      ]);
      const brief = renderBrief({ project, recall, nextStep, at: nowIso() });
      if (!brief) {
        info(`no brief for ${shortId(agent?.id)}: memory has nothing for "${project}"`);
        return '';
      }
      inject(agent, brief, 'brief');
      info(`brief injected for ${shortId(agent?.id)} (${project})`);
      return brief;
    } catch (error) {
      record(state, 'brief', error);
      return '';
    }
  };

  // ------------------------------------------------------------- checkpoint

  /**
   * Write one checkpoint.
   *
   * The tail is snapshotted *synchronously* by the caller before this runs: a compaction can
   * replace the surface immediately after `compaction/start`, and the text this note is about
   * is precisely the text about to disappear.
   */
  const writeCheckpoint = async (agent, reason, { messages, turn }) => {
    const state = stateFor(agent);
    if (!config.checkpoint.enabled) return { written: false, why: 'disabled' };
    if (!writeReady()) return { written: false, why: 'the write server is not connected' };

    const verdict = shouldCheckpoint({
      reason,
      messages,
      lastCheckpointTurn: state.lastCheckpointTurn,
      turn,
      config: config.checkpoint,
    });
    if (!verdict.write) return { written: false, why: verdict.why };

    const project = projectFor(agent);
    const sessionId = String(agent?.id ?? '');
    const { humans } = summarise(messages);
    const tail = transcriptTail(messages, {
      maxMessages: config.checkpoint.tailMessages,
      maxChars: config.checkpoint.tailChars,
    });
    if (!tail.trim()) return { written: false, why: 'nothing to summarise' };

    const at = nowIso();
    try {
      const stored = await bridge.call(WRITE_SERVER, AMS_TOOLS.checkpoint, {
        project,
        session_id: sessionId,
        reason,
        digest: tail,
        users: humans,
        at,
      }, { timeoutMs: config.checkpoint.timeoutMs });
      // A checkpoint at turn N satisfies the cooldown for turns up to N + minTurnGap, so the
      // next one is due at N + minTurnGap. Storing N here would make `minTurnGap: 2` mean a gap
      // of three, which is exactly the off-by-one a "cooldown" reads as working correctly.
      state.lastCheckpointTurn = turn + config.checkpoint.minTurnGap;
      state.checkpoints += 1;
      info(
        `checkpoint ${reason} for ${shortId(sessionId)}: ${checkpointSignature({
          project,
          sessionId,
          reason,
          humans,
        })} -> ${stored?.fact_id ?? '?'}`,
      );
      return {
        written: true,
        why: verdict.why,
        factId: stored?.fact_id,
        noteFactId: stored?.note_fact_id,
        markdown: renderCheckpoint({ project, sessionId, reason, note: '', tail, at }),
      };
    } catch (error) {
      record(state, `checkpoint (${reason})`, error);
      return { written: false, why: errorText(error) };
    }
  };

  /**
   * Run a checkpoint under this plugin's own deadline.
   *
   * The AMS server has its own tool timeout and the side LLM has a 60 s one; a turn boundary
   * that waits for both is a hang. ``turn-stopping`` is not on the compaction path, so it gets
   * the shorter budget: losing a best-effort note is cheaper than a late turn.
   */
  const checkpointWithDeadline = async (agent, reason, snapshot, timeoutMs) => {
    let timer;
    const deadline = new Promise((resolve) => {
      timer = setTimeout(() => resolve({ written: false, why: 'timed out' }), timeoutMs);
      timer.unref?.();
    });
    try {
      return await Promise.race([writeCheckpoint(agent, reason, snapshot), deadline]);
    } finally {
      clearTimeout(timer);
    }
  };

  // --------------------------------------------------------------- remember

  /**
   * Handle explicit instructions in the messages entering a step.
   *
   * Extraction is AMS's side-LLM call and the write is AMS's own provenance path — the session
   * model is not consulted about either (G2). What this does is recognise the *intent* ("the
   * user asked to remember"), which only the harness knows because only the harness sees
   * `source.kind`.
   */
  const handleRemember = async (agent, messages, turn) => {
    const state = stateFor(agent);
    if (!config.remember.enabled) return;
    if (!writeReady()) return;

    const found = rememberInstructions(messages);
    for (const item of found) {
      // The turn number is the key, not the text: the same words in a later turn are a new
      // instruction, and a retry inside one turn is not.
      const key = `${turn}:${item.turn}`;
      if (state.remembered.has(key)) continue;
      state.remembered.add(key);

      const project = projectFor(agent);
      try {
        const stored = await bridge.call(WRITE_SERVER, AMS_TOOLS.remember, {
          project,
          session_id: String(agent?.id ?? ''),
          instruction: item.instruction,
          at: nowIso(),
        }, { timeoutMs: config.remember.timeoutMs });
        const facts = Array.isArray(stored?.stored) ? stored.stored : [];
        if (!facts.length) {
          info(`记住 at turn ${turn}: the extractor found no fact in ${JSON.stringify(item.instruction.slice(0, 60))}`);
          if (config.remember.confirm) {
            inject(
              agent,
              '这条「记住」没有写入任何事实：抽取器没有从中找到可记录的断言。可以把它说得更具体一些。',
              'remember-empty',
            );
          }
          continue;
        }
        info(`记住 at turn ${turn}: stored ${facts.length} fact(s) in ${project}`);
        if (config.remember.confirm) inject(agent, rememberConfirmation(facts), 'remember');
      } catch (error) {
        // Leave the key unrecorded so a retry can still write it.
        state.remembered.delete(key);
        record(state, 'remember', error);
      }
    }
  };

  // ---------------------------------------------------------- registrations

  disposers.push(
    ctx.on('agent/created', () => {
      // Nothing is awaited here on purpose: creation is on the path the user is watching, and
      // the brief has until the first step to arrive.
    }),
  );

  disposers.push(
    ctx.on('agent/pre-step', async (payload, next) => {
      const decision = await next();
      if (decision?.kind !== 'enter') return decision;
      const agent = payload?.agent;
      if (!agent) return decision;
      const turn = Number(payload?.turn ?? 0);

      // The brief first: the messages entering this step are the ones it belongs in.
      await deliverBrief(agent);
      try {
        await handleRemember(agent, messagesOf(decision, payload).slice(-SCAN_WINDOW), turn);
      } catch (error) {
        record(stateFor(agent), 'pre-step', error);
      }
      return decision;
    }),
  );

  disposers.push(
    ctx.on('agent/turn-stopping', async (payload = {}) => {
      if (!config.checkpoint.enabled || !config.checkpoint.onTurn) return;
      const agent = payload.agent ?? ctx.agents?.currentInitiator?.();
      if (!agent || payload.signal?.aborted) return;
      const turn = Number(payload.turn ?? 0);
      // Snapshot now: the surface may change while the write is in flight.
      const messages = visibleMessages(agent);
      // The reason carries which budget was spent: "turn" is the periodic note, "threshold" is a
      // conversation that grew past the size limit before the period came round. Both go through
      // the same cooldown, which is what keeps a long turn from buying two notes.
      const reason = summarise(messages).chars >= config.checkpoint.thresholdChars ? 'threshold' : 'turn';
      await enqueue(String(agent.id), () =>
        checkpointWithDeadline(agent, reason, { messages, turn }, config.checkpoint.timeoutMs),
      );
    }),
  );

  /**
   * ``session/event`` for the compaction boundary.
   *
   * `compaction/start` is appended before the summariser runs, and the surface still holds the
   * span it is about to replace — so this copies the text synchronously and only the write is
   * asynchronous. `session/flush` is the other candidate; it is the durability checkpoint and
   * fires for reasons that are not compaction, which would make a forced write happen on every
   * flush instead of once per compaction.
   */
  disposers.push(
    ctx.on('session/event', (session, event) => {
      if (!config.checkpoint.enabled || !config.checkpoint.onCompaction) return;
      if (event?.type !== 'compaction/start') return;
      const agent = agentForSession(session);
      if (!agent) return;
      const state = stateFor(agent);
      if (!writeReady()) {
        record(state, 'checkpoint (compaction)', 'the write server is not connected');
        return;
      }
      const messages = visibleMessages(agent);
      // A compaction is not a turn, so it has no turn number of its own; it takes the next one
      // after whatever the cooldown already covers. The signature only needs to be distinct.
      const turn = Math.max(Number(state.lastCheckpointTurn) || 0, state.checkpoints) + 1;
      void enqueue(String(agent.id), () =>
        checkpointWithDeadline(agent, 'compaction', { messages, turn }, config.checkpoint.timeoutMs),
      );
    }),
  );

  /** The live agent that owns a session, if any. */
  function agentForSession(session) {
    try {
      const found = ctx.agents?.get?.(session?.id ?? '');
      if (found) return found;
    } catch {
      // Not every composition routes agents through the registry; fall through.
    }
    for (const [id, state] of sessions) {
      if (id === session?.id) return { id, session, inject: undefined };
    }
    return null;
  }

  return {
    deliverBrief,
    writeCheckpoint,
    handleRemember,
    /** What each session has done so far; for a status surface and for tests. */
    snapshot() {
      return [...sessions.values()].map((state) => ({
        id: state.id,
        briefDelivered: state.briefDelivered,
        lastCheckpointTurn: state.lastCheckpointTurn,
        checkpoints: state.checkpoints,
        remembered: state.remembered.size,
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