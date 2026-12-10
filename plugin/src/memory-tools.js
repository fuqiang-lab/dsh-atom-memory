/**
 * The four tools the model sees for long-term memory.
 *
 * ## Why these are not the MCP tools
 *
 * AMS exposes sixteen MCP tools, and every one of them is written for the plugin's hooks: an
 * operator's vocabulary of projects, fences, tombstones, views, edges and coverage. That
 * vocabulary is the price of a memory that can be audited, and it is the wrong thing to put in
 * front of a model whose only job is to remember and recall.
 *
 * So the MCP servers are mounted read-only-for-humans and *masked* from the model with
 * `ctx.tools.restrict()`, and this module registers four tools that speak the model's language
 * instead:
 *
 * | tool | AMS tool | intent |
 * |---|---|---|
 * | `memory_read` | `memory_recall` | "what do you know about X" — prose plus citations |
 * | `memory_search` | `memory_search` | "which facts mention X" — ids and scores only |
 * | `memory_add` | `hook_remember` | "remember that …" — an instruction, not a fact list |
 * | `memory_lookup` | `memory_fact` | "why do you believe that" — one fact's whole record |
 *
 * ## The mask is computed, not hardcoded
 *
 * `tools.restrict()` rejects an unknown name, and it rejects it by *throwing* — so a deny list
 * that named a tool this AMS build does not have would take down the whole restriction, and
 * silently let every MCP tool through. The names are read from the registry instead. A build
 * with fewer tools masks fewer tools; a build with more masks more. Neither can fail.
 *
 * ## Why the mask is on the agent, not the root
 *
 * `restrict()` masks *global* tools, and the MCP client registers `mcp__ams__*` globally. A
 * mask on the root scope would hide them from the hooks too — `ctx.tools.execute` resolves
 * through the same registry — and every checkpoint would stop writing. Placing it on the
 * agent's own scope leaves the plugin's own dispatch untouched, which is the one thing that
 * must keep working.
 */

import { PLUGIN_TOOL_NAMES, PLUGIN_TOOLS } from './memory-tool-names.js';
import { importFromInstall } from './profile-tool.js';

/**
 * The mask for one agent: every global tool whose name belongs to an AMS MCP server.
 *
 * Errors thrown by the prefix test are swallowed per name, not per list: one odd registry entry
 * must not cost the mask its remaining names.
 *
 * @param {(prefix: string) => string[]} listNames reads the registry's global names
 * @param {readonly string[]} servers the MCP server names to mask
 * @returns {string[]} the names to deny
 */
export function maskableNames(listNames, servers) {
  const deny = [];
  for (const server of servers) {
    const prefix = `mcp__${server}__`;
    let names = [];
    try {
      names = listNames(prefix) ?? [];
    } catch {
      continue;
    }
    for (const name of names) {
      if (typeof name === 'string' && name.startsWith(prefix) && !deny.includes(name)) {
        deny.push(name);
      }
    }
  }
  return deny;
}

/**
 * Build the four definitions.
 *
 * `defineTool`, `bridge` and `project` are passed in rather than imported so this module stays
 * testable without a running harness: the shapes it produces are what the tests pin.
 *
 * @param {object} deps
 * @param {(options: object) => object} deps.defineTool the installed `defineTool` helper
 * @param {{call: Function}} deps.bridge the AMS bridge (`createBridge`)
 * @param {() => string} deps.projectFor resolves the project fence for the calling agent
 * @param {(agent: object) => {sessionId: string}} deps.sessionFor resolves session identity
 * @returns {object[]} registry-ready definitions, in the order a model should consider them
 */
export function buildMemoryTools({ defineTool, bridge, projectFor, sessionFor }) {
  /**
   * Every AMS call goes through one place so the project fence can never be forgotten, and every
   * call carries the step's cancellation straight through: `exec.signal` is what the harness
   * aborts at this tool's own `timeoutMs`, and passing it down is the difference between a slow
   * recall that stops on time and a tool that ignores its caller. The inner dispatch deliberately
   * passes neither `agent` nor `toolSet`: those two apply the step's scoped mask, which denies
   * the very `mcp__ams__*` names this call is made of.
   */
  const callRead = async (tool, args, exec) =>
    bridge.call('ams', tool, { project: projectFor(), ...args }, { signal: exec?.signal });
  const callWrite = async (tool, args, exec) =>
    bridge.call('ams_writer', tool, { project: projectFor(), ...args }, { signal: exec?.signal });

  return [
    defineTool({
      name: PLUGIN_TOOLS.read,
      description:
        'Recall what you know about something from long-term memory. Use this before asking the '
        + 'user to repeat context they have already given you. Returns the remembered text with '
        + 'citations, plus any contradictions the memory holds: when it returns two answers that '
        + 'disagree, present both and say they disagree rather than choosing one. A fact with no '
        + 'citation is not something you should state as known.',
      parameters: {
        query: { type: 'string', required: true, description: 'What to recall, in natural language.' },
        tokens: { type: 'integer', description: 'Budget for the returned context. Omit for the default.' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: true,
          properties: {
            query: { type: 'string', required: true, description: 'The query this context answers.' },
            context: { type: 'string', description: 'The packed memory text, with citations.' },
            coverage_line: { type: 'string', description: 'What was withheld, in one line, when anything was.' },
            tokens: { type: 'integer', description: 'Tokens the returned context spends.' },
          },
        },
        render: (_args, value) => renderRecall(value),
      },
      timeoutMs: 120_000,
      isConcurrencySafe: () => true,
      presentCall: () => ({ card: 'generic', title: 'Recall memory', kind: 'read' }),
      async execute({ query, tokens }, exec) {
        const result = await callRead('memory_recall', tokens === undefined ? { query } : { query, tokens }, exec);
        return { query, ...result };
      },
    }),

    defineTool({
      name: PLUGIN_TOOLS.search,
      description:
        'Find which remembered facts mention something, without returning their contents. Use '
        + 'this when you only need to know whether something is remembered, or to get fact ids '
        + 'to pass to memory_lookup. Prefer memory_read when you want the actual answer.',
      parameters: {
        query: { type: 'string', required: true, description: 'What to search for.' },
        limit: { type: 'integer', description: 'Maximum number of matches.' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: true,
          properties: {
            query: { type: 'string', required: true, description: 'The query these hits answer.' },
            hits: {
              type: 'array',
              description: 'Ranked hits, best first: fact id, score, and the statement it scores.',
              items: { type: 'object', additionalProperties: true },
            },
            elapsed_ms: { type: 'number', description: 'How long the search took.' },
          },
        },
        render: (_args, value) => renderSearch(value),
      },
      timeoutMs: 120_000,
      isConcurrencySafe: () => true,
      presentCall: () => ({ card: 'generic', title: 'Search memory', kind: 'read' }),
      async execute({ query, limit }, exec) {
        const result = await callRead('memory_search', limit === undefined ? { query } : { query, limit }, exec);
        return { query, ...result };
      },
    }),

    defineTool({
      name: PLUGIN_TOOLS.add,
      description:
        'Ask long-term memory to remember something. Pass the instruction as the user expressed '
        + 'it — what they said or clearly agreed to — and the memory system decides the facts. Do '
        + 'not decompose it into fact objects yourself; pass the instruction and let it be '
        + 'extracted, so provenance is preserved. Call this when the user says to remember '
        + 'something, states a durable preference, or corrects something you had wrong.',
      parameters: {
        instruction: { type: 'string', required: true, description: 'The instruction to remember, verbatim.' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: true,
          properties: {
            instruction: { type: 'string', required: true, description: 'The instruction as it was passed.' },
            stored: {
              type: 'array',
              description: 'The facts the instruction produced, with their ids and status.',
              items: { type: 'object', additionalProperties: true },
            },
            block_id: { type: 'string', description: 'The stored block the facts were extracted from.' },
          },
        },
        render: (_args, value) => renderAdded(value),
      },
      timeoutMs: 180_000,
      isConcurrencySafe: () => false,
      presentCall: () => ({ card: 'generic', title: 'Add to memory', kind: 'write' }),
      async execute({ instruction }, exec) {
        const { sessionId } = sessionFor();
        const result = await callWrite('hook_remember', { session_id: sessionId, instruction }, exec);
        return { instruction, ...result };
      },
    }),

    defineTool({
      name: PLUGIN_TOOLS.lookup,
      description:
        'Look up one fact by id: its full record, what evidence it rests on, what it is '
        + 'connected to, and what has happened to it. Use this to explain why you believe '
        + 'something, or why a fact no longer appears in recall.',
      parameters: {
        fact_id: { type: 'string', required: true, description: 'Fact id, as returned by memory_read or memory_search.' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: true,
          properties: {
            fact_id: { type: 'string', required: true, description: 'The fact that was looked up.' },
            statement: { type: 'string', description: 'The fact text, empty when it is not visible to the model.' },
            state: {
              type: 'object',
              additionalProperties: true,
              description: 'The three state axes: lifecycle, validity and visibility.',
            },
          },
        },
        render: (_args, value) => textBlocks(jsonText(value)),
      },
      timeoutMs: 120_000,
      isConcurrencySafe: () => true,
      presentCall: () => ({ card: 'generic', title: 'Look up fact', kind: 'read' }),
      async execute({ fact_id: factId }, exec) {
        const result = await callRead('memory_fact', { fact_id: factId }, exec);
        return { fact_id: factId, ...result };
      },
    }),
  ];
}

/**
 * The model-facing text of a result.
 *
 * `defineTool` validates the returned value against `output.schema` and then hands the *model*
 * only what `output.render` returns: a definition without a render function does not exist as
 * far as the model is concerned, and the harness refuses to build one. So each tool below turns
 * AMS's payload into the few lines a model can act on, and keeps its storage vocabulary out of
 * them.
 */

/** One content block. Every memory answer is text; nothing here needs a card. */
const textBlocks = (text) => [{ type: 'text', text }];

/** The payload as JSON, for the one tool whose answer *is* a record. */
function jsonText(value) {
  try {
    return JSON.stringify(value, null, 2) ?? String(value);
  } catch {
    return String(value);
  }
}

/** `memory_read`: the packed context first, then what was withheld from it. */
function renderRecall(value) {
  if (typeof value === 'string') return textBlocks(value);
  const context = typeof value?.context === 'string' ? value.context.trim() : '';
  const coverage = typeof value?.coverage_line === 'string' ? value.coverage_line.trim() : '';
  if (!context) {
    return textBlocks(coverage ? `Memory has nothing on that. ${coverage}` : 'Memory has nothing on that.');
  }
  return textBlocks(coverage ? `${context}\n\n${coverage}` : context);
}

/** `memory_search`: ids, scores and the statement each one scores, one per line. */
function renderSearch(value) {
  const hits = Array.isArray(value?.hits) ? value.hits : [];
  if (hits.length === 0) return textBlocks('Memory holds no fact mentioning that.');
  const lines = hits.map((hit) => {
    const id = typeof hit?.fact_id === 'string' ? hit.fact_id : '(no id)';
    const score = typeof hit?.score === 'number' ? ` (${hit.score.toFixed(4)})` : '';
    const statement = typeof hit?.statement === 'string' && hit.statement ? ` ${hit.statement}` : '';
    return `- ${id}${score}${statement}`;
  });
  return textBlocks(lines.join('\n'));
}

/** `memory_add`: what was stored, and what it contradicts. */
function renderAdded(value) {
  const stored = Array.isArray(value?.stored) ? value.stored : [];
  if (stored.length === 0) {
    return textBlocks('Nothing was stored: the instruction stated no durable fact.');
  }
  const lines = stored.map((fact) => {
    const id = typeof fact?.fact_id === 'string' ? fact.fact_id : '(no id)';
    const status = typeof fact?.status === 'string' ? `[${fact.status}] ` : '';
    const statement = typeof fact?.statement === 'string' ? fact.statement : '';
    const conflicts = Array.isArray(fact?.contradiction_with) ? fact.contradiction_with : [];
    const clash = conflicts.length > 0 ? ` — contradicts ${conflicts.join(', ')}` : '';
    return `- ${id} ${status}${statement}${clash}`;
  });
  return textBlocks(lines.join('\n'));
}

/**
 * Install the four tools and hide the raw MCP surface from the model.
 *
 * The mask is installed on each agent's own context, inside that agent's effect, and the
 * disposer is also kept in the plugin's effect: either teardown removes it, which is the
 * two-owner rule for registrations on another context.
 *
 * The four definitions are built here rather than by the caller because they need the `defineTool`
 * helper, which lives in the running installation's `app.asar` and is therefore resolved
 * asynchronously. A composition that cannot resolve it -- or that hands it definitions the
 * installed version refuses to build -- keeps the mask (the model then sees no memory tools at
 * all, which is honest) rather than exposing the MCP surface as a fallback, and rather than
 * failing the host's load.
 *
 * @param {object} options
 * @param {object} options.ctx the plugin's context
 * @param {object} options.logger logger with `warn`/`info`
 * @param {{bridge: object, projectFor: Function, sessionFor: Function}} options.tools the AMS bridge and fences
 * @param {readonly string[]} options.servers MCP server names whose tools the model must not see
 * @returns {{dispose: Function, ready: Promise<void>, snapshot: Function}} disposer, readiness, diagnostics
 */
export function installMemoryTools({ ctx, logger, tools, servers, resolveDefineTool = defaultDefineTool }) {
  const disposers = [];
  /** Per-agent records, for the settings page: what was masked and what failed. */
  const records = new Map();

  let disposed = false;
  const dispose = () => {
    if (disposed) return;
    disposed = true;
    for (const disposeOne of disposers.splice(0)) {
      try {
        disposeOne();
      } catch {
        // A disposer that throws during teardown must not stop the next one: unload is the
        // last chance to release these registrations.
      }
    }
    records.clear();
  };

  /**
   * Read the registry's global tool names under one prefix.
   *
   * `definitions()` is the documented reader; it is called with no scope so it answers for the
   * global set, and the prefix filter is applied here rather than trusting the argument.
   */
  const listNames = (prefix) => {
    const all = ctx.tools?.definitions?.() ?? [];
    const names = [];
    for (const entry of all) {
      const name = typeof entry === 'string' ? entry : entry?.name;
      if (typeof name === 'string' && name.startsWith(prefix)) names.push(name);
    }
    return names;
  };

  /** Register the four tools once, on the plugin's own scope: every agent inherits them. */
  const ready = (async () => {
    let defineTool;
    try {
      defineTool = await resolveDefineTool();
    } catch (error) {
      // No resolver, no model-facing tools. The mask still runs below, so the failure is
      // "the model cannot use memory" rather than "the model sees AMS's internals".
      logger.warn?.(`ams: memory tools unavailable: ${errorMessage(error)}`);
      return;
    }
    let definitions;
    try {
      definitions = buildMemoryTools({ defineTool, ...tools });
    } catch (error) {
      // A definition the harness refuses to build is this plugin's bug, not the session's:
      // the model goes without memory tools, the mask below still hides AMS, and the host starts.
      logger.warn?.(`ams: memory tools unavailable: ${errorMessage(error)}`);
      return;
    }
    for (const definition of definitions) {
      if (disposed) return;
      try {
        disposers.push(ctx.tools.register(definition));
      } catch (error) {
        // A collision is a deployment mistake worth naming; the rest still register.
        logger.warn?.(`ams: could not register ${definition?.name}: ${errorMessage(error)}`);
      }
    }
    if (!ctx.systemPrompt) return;
    // Not cached: an assembly's tool set decides whether each name is shown, and that set
    // changes between steps (a restricted step, a subagent). A cache here would keep announcing
    // a tool the step can no longer call, which is the exact failure this text exists to avoid.
    const isVisible = (name, scope, toolSet) => ctx.tools.get(name, scope, toolSet) !== undefined;
    disposers.push(ctx.systemPrompt.section(memoryPromptSection(ctx, isVisible)));
  })();

  /**
   * Hide the MCP surface from one agent.
   *
   * Deliberately tolerant: a session that cannot be masked still works, it just sees the raw
   * tools. That is a worse prompt, not a broken session, and failing creation over it would
   * make a cosmetic regression into an outage.
   *
   * The mask is *retried* until it lands, because the two events it depends on race: MCP tools
   * are registered when the stdio handshake completes, which can be after the agent exists. A
   * one-shot mask at `agent/created` would silently do nothing on most cold starts — the exact
   * case where a leaked MCP surface would ship.
   */
  const maskAgent = (agent) => {
    const id = String(agent?.id ?? '');
    const record = records.get(id) ?? { agent: id, masked: [], error: '', attempts: 0 };
    records.set(id, record);
    const agentTools = agent?.ctx?.tools;
    if (!agentTools?.restrict) {
      record.error = 'the agent context has no tools service';
      return;
    }
    if (record.masked.length) return;
    record.attempts += 1;
    const deny = maskableNames(listNames, servers);
    if (deny.length === 0) {
      // Nothing yet: the MCP client has not finished registering. A retry listener picks this
      // up; see `maskPending` below.
      record.error = 'no MCP tools registered yet';
      return;
    }
    try {
      // `restrict()` returns its own disposer and does not need an effect to be installed: on
      // an agent context there is no `ctx.effect`, and wrapping it would only add a second way
      // for the installation to fail. The disposer is kept so teardown can lift the mask.
      const disposeMask = agentTools.restrict({ deny });
      record.masked = deny;
      record.error = '';
      if (typeof disposeMask === 'function') {
        disposers.push(() => {
          try {
            disposeMask();
          } catch {
            // Agent teardown: nothing left to protect.
          }
        });
      }
      logger.info?.(`ams: hid ${deny.length} MCP tool(s) from the model in session ${id}`);
    } catch (error) {
      record.error = errorMessage(error);
      logger.warn?.(`ams: could not hide MCP tools from session ${id}: ${record.error}`);
    }
  };

  /** Every agent that exists but has not been masked yet. */
  const unmasked = () => {
    const live = [];
    for (const [id, record] of records) {
      if (record.masked.length) continue;
      let agent = null;
      try {
        agent = ctx.agents?.get?.(id) ?? null;
      } catch {
        agent = null;
      }
      if (agent) live.push(agent);
    }
    return live;
  };

  /**
   * Retry the mask for agents that are still waiting on the MCP connection.
   *
   * The MCP client announces nothing when its tools land, so the retry is driven by the next
   * thing that certainly happens after a handshake: a prompt step. That keeps the mechanism
   * passive — no polling timer — and still covers the first turn, which is the one that matters.
   */
  const maskPending = () => {
    for (const agent of unmasked()) {
      try {
        maskAgent(agent);
      } catch (error) {
        logger.warn?.(`ams: masking retry failed: ${errorMessage(error)}`);
      }
    }
  };

  disposers.push(
    ctx.on('agent/created', (payload) => {
      try {
        maskAgent(payload?.agent);
      } catch (error) {
        logger.warn?.(`ams: masking failed: ${errorMessage(error)}`);
      }
    }),
  );

  // Keep unmasked agents recorded even when creation ran before any MCP tool existed.
  disposers.push(
    ctx.on('agent/pre-step', async (payload, next) => {
      const decision = await next();
      try {
        maskPending();
      } catch {
        // A step must never fail because the mask could not be re-applied; the next step retries.
      }
      return decision;
    }),
  );

  return {
    dispose,
    ready,
    /** What each session was masked from, and why it failed; for a status surface and tests. */
    snapshot: () => [...records.values()].map((record) => ({ ...record })),
  };
}

/**
 * Resolve `defineTool` out of the running installation.
 *
 * `@deepseek-ai/dsh-tools` is not a dependency this bundle can declare: it is part of the
 * harness the plugin runs inside, so it is imported from the installation at load. Separated
 * into a named function so the install path can be tested without one.
 */
const defaultDefineTool = async () => {
  const { defineTool } = await importFromInstall('@deepseek-ai/dsh-tools');
  return defineTool;
};

/** A message from an unknown thrown value. */
function errorMessage(error) {
  return error instanceof Error ? error.message : String(error ?? 'unknown error');
}

/**
 * The system-prompt section that tells the model it has a long-term memory.
 *
 * Four sentences, because the model needs to know that memory *exists*, that recalling costs
 * nothing and repeating yourself costs a turn, and how to handle the one case that recurs: two
 * remembered answers that disagree. It deliberately says nothing about projects, fences,
 * tombstones, coverage or edges — those are the implementation's words, and a model told about
 * them starts reasoning about the storage instead of the user.
 *
 * The text is a function so it disappears when the tools are not registered for a step: naming
 * a tool a step cannot call is worse than saying nothing.
 *
 * @param {object} ctx the plugin context, for the section order
 * @param {(name: string, scope?: object, toolSet?: object) => boolean} isVisible
 * @returns {{name: string, order: number, text: (context: object) => string}}
 */
export function memoryPromptSection(ctx, isVisible) {
  let order = 0;
  try {
    order = ctx.systemPrompt.getSectionOrder('TOOL_WEB_FETCH');
  } catch {
    order = 0;
  }
  return {
    name: 'tool:atom-memory',
    order,
    text: ({ scope, toolSet }) => {
      const visible = PLUGIN_TOOL_NAMES.filter((name) => isVisible(name, scope, toolSet));
      if (visible.length === 0) return '';
      return renderMemoryGuidance(visible);
    },
  };
}

/**
 * Wording, built from the tools that are actually callable.
 *
 * Every sentence names a tool only if it is registered, so a profile that disables writing gets
 * guidance that never promises `memory_add`.
 *
 * @param {readonly string[]} visible the memory tool names this step can call
 * @returns {string}
 */
export function renderMemoryGuidance(visible) {
  const has = (name) => visible.includes(name);
  // Nothing callable means no guidance at all: an empty frame on every step trains the model to
  // skip the frame, and a paragraph about a memory it cannot reach is worse than silence.
  if (!visible.length) return '';
  // Headings are `##` because the client folds this section by its Markdown headings, and a
  // short line per tool beats a paragraph the model skims past.
  const lines = [
    'You have a long-term memory that persists across sessions: it is how you know the user\'s work, '
    + 'preferences and past decisions without them repeating any of it.',
  ];

  const readLines = [];
  if (has(PLUGIN_TOOLS.read)) {
    readLines.push(
      `- \`${PLUGIN_TOOLS.read}\` — what you actually know about a topic. Use it instead of asking the user `
      + 'to restate context they already gave you, and before claiming you don\'t know something that may be stored.',
    );
  }
  if (has(PLUGIN_TOOLS.search)) {
    readLines.push(
      `- \`${PLUGIN_TOOLS.search}\` — whether something is stored at all; returns ids, not content.`,
    );
  }
  if (has(PLUGIN_TOOLS.lookup)) {
    readLines.push(
      `- \`${PLUGIN_TOOLS.lookup}\` — the full record behind one fact, for citing why you believe it.`,
    );
  }
  if (readLines.length) lines.push('## Read\n\n' + readLines.join('\n'));

  if (has(PLUGIN_TOOLS.add)) {
    lines.push(
      '## Write\n\n'
      + `- \`${PLUGIN_TOOLS.add}\` — when the user asks you to remember something, states a lasting `
      + 'preference, or corrects you. Pass their instruction verbatim and let memory derive the facts; do not '
      + 'decompose it into fact objects yourself.\n'
      + '- Never store transient details, or anything the user has not agreed to keep.',
    );
  }

  lines.push(
    '## Integrity\n\n'
    + '- Memory may contain conflicting entries. Surface both and state that they conflict; never silently '
    + 'pick one.\n'
    // Without a reading tool there is no citation to point at, so the rule would name a capability
    // this step does not have.
    + (visible.some((name) => name !== PLUGIN_TOOLS.add)
      ? '- Only tool-cited statements are memories. Anything else is your inference — say so.'
      : '- Anything you did not get from memory this session is your inference — say so.'),
  );

  return lines.join('\n\n');
}