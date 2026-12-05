/**
 * dsh-atom-memory — Host plugin.
 *
 * Maps the DSH-Memory design specification onto DeepSeek Harness extension
 * points:
 *
 *   tools            memory_add / memory_search / memory_forget  (§3.1)
 *   systemPrompt     stable strategy section + dynamic state     (§3.3)
 *   agent events     first-turn pre-injection, rule capture,
 *                    buffer flush, session-end flush            (§4–§6)
 *   connection.fetch Settings → Memory transport                  (§13)
 *
 * All durable work is delegated to the AMS Python sidecar; this process keeps
 * only derived per-session state.
 */

import { fileURLToPath } from 'node:url';

import { AmsBridge } from './lib/bridge.js';
import { createSettingsHandler, ROUTE_PATH } from './lib/api.js';
import { backendPluginOverrides, loadBackendSettingsSync } from './lib/backend-settings.js';
import { ConfigError, normalizeConfig } from './lib/config.js';
import { createDshExtractor } from './lib/dsh-model.js';
import { loadPrompts } from './lib/prompts.js';
import { loadRules, matchRules } from './lib/rules.js';
import { MemoryRuntime, messageText } from './lib/runtime.js';
import { buildToolDefinitions } from './lib/tools.js';

export const name = 'dsh-atom-memory';
export const inject = ['tools', 'systemPrompt'];

const STRATEGY_SECTION = 'dsh-memory:strategy';
const DYNAMIC_SECTION = 'dsh-memory:dynamic';
const STATE_CONTEXT = 'dsh-memory:state';

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function collectUserText(messages) {
  if (!Array.isArray(messages)) return '';
  const texts = messages
    .filter(message => message?.role === 'user')
    .map(messageText)
    .filter(text => text.trim());
  return texts.slice(-3).join('\n').trim();
}

function traceEntry(exec, result) {
  const value = result?.value;
  let summary;
  try {
    summary = typeof value === 'string' ? value : JSON.stringify(value);
  } catch {
    summary = String(value);
  }
  return {
    name: String(exec?.name ?? 'tool'),
    arguments: exec?.arguments,
    result: String(summary ?? '').slice(0, 500),
  };
}

export function apply(ctx, rawConfig) {
  const logger = ctx.logger ?? {
    info: message => console.info(message),
    warn: message => console.warn(message),
    error: message => console.error(message),
    debug: () => {},
  };

  const pluginConfig = rawConfig ?? {};
  const configContext = { packageDir: fileURLToPath(new URL('.', import.meta.url)) };
  let config;
  try {
    config = normalizeConfig(pluginConfig, configContext);
    // The settings page owns the two model endpoints (§13「记忆后端」); its
    // document beats the plugin row whenever the user has saved something.
    const savedBackend = loadBackendSettingsSync(config.backendSettingsPath);
    if (Object.keys(savedBackend).length > 0) {
      config = normalizeConfig(
        { ...pluginConfig, ...backendPluginOverrides(savedBackend) },
        configContext,
      );
    }
  } catch (error) {
    if (error instanceof ConfigError) throw error;
    throw new ConfigError(`dsh-atom-memory: invalid config: ${error.message}`);
  }

  // Extraction falls back to the model DSH is configured with when no side
  // endpoint is set, so "留空" still means real extraction, not the offline
  // line splitter.
  const extractor = createDshExtractor({
    getLlm: () => ctx.get('llm'),
    getDefaultModel: () => {
      try {
        return ctx.get('agentDefaultModel')?.currentSelection?.() ?? null;
      } catch {
        return null;
      }
    },
    logger,
    // AMS's own side-LLM default is 30 s; keep extraction in the same order of
    // magnitude even when the bridge request timeout is tuned lower.
    timeoutMs: Math.max(30000, config.bridgeRequestTimeoutMs),
  });
  ctx.inject(['llm', 'agentDefaultModel'], () => {
    const selection = extractor.describe();
    if (selection) {
      logger.info?.(
        `atom-memory: extraction falls back to the DSH model ${selection.provider}/${selection.model}`,
      );
    }
  });

  let prompts = null;
  try {
    prompts = loadPrompts({ dir: config.promptsDir, version: config.promptVersion });
  } catch (error) {
    logger.error?.(`atom-memory: prompt fragments disabled: ${error.message}`);
  }

  let ruleSet = { rules: [] };
  if (config.deterministicRulesEnabled) {
    try {
      ruleSet = loadRules(config.deterministicRulesPath);
      logger.info?.(`atom-memory: loaded ${ruleSet.rules.length} deterministic rule class(es)`);
    } catch (error) {
      logger.warn?.(`atom-memory: deterministic rules disabled: ${error.message}`);
    }
  }

  const bridge = new AmsBridge({
    python: config.amsPython,
    libPath: config.amsLibPath || undefined,
    logger,
    debug: false,
    startTimeoutMs: config.bridgeStartTimeoutMs,
    requestTimeoutMs: config.bridgeRequestTimeoutMs,
  });
  const runtime = new MemoryRuntime({
    config,
    bridge,
    rules: ruleSet,
    prompts,
    logger,
    extractor,
    rawConfig: pluginConfig,
  });

  // Start the backend early; first-turn pre-injection should not pay for the
  // Python import. Failure is degraded, never fatal (§7).
  ctx.effect(() => {
    void runtime.ensureBackend().catch(error => {
      const problem = runtime.backendProblem;
      if (problem) {
        logger.warn?.(
          `atom-memory: memory backend unavailable — missing Python packages: ${problem.packages.join(', ')}. ` +
            `Install them with: ${problem.command} (then restart DSH)`,
        );
        return;
      }
      logger.warn?.(`atom-memory: backend unavailable at startup: ${error.message}`);
    });
    return () => {
      void runtime.shutdown();
    };
  }, 'atom-memory: backend lifecycle');

  // ---- tools (§3.1) -----------------------------------------------------
  for (const definition of buildToolDefinitions(runtime)) {
    ctx.effect(
      () => ctx.tools.register(definition),
      `atom-memory: tool ${definition.name}`,
    );
  }

  // ---- prompt fragments (§3.3) -----------------------------------------
  if (config.promptFragmentsEnabled && prompts) {
    ctx.effect(
      () =>
        ctx.systemPrompt.section({
          name: STRATEGY_SECTION,
          order: 10250,
          text: prompts.strategy,
          interpolate: false,
        }),
      'atom-memory: strategy section',
    );
    ctx.effect(
      () =>
        ctx.systemPrompt.section({
          name: DYNAMIC_SECTION,
          order: 10255,
          text: assembly => runtime.dynamicSection(assembly?.scope),
          interpolate: false,
        }),
      'atom-memory: dynamic section',
    );
    ctx.effect(
      () =>
        ctx.systemPrompt.context({
          name: STATE_CONTEXT,
          order: 300,
          text: assembly => runtime.stateContext(assembly?.scope),
        }),
      'atom-memory: state context',
    );
  }

  // ---- lifecycle hooks (§4–§6) -----------------------------------------
  ctx.on('agent/created', payload => {
    runtime.stateFor(payload?.agent, { create: true });
  });

  ctx.on('agent/inbox/claimed', payload => {
    const { agent, message, turn } = payload ?? {};
    const state = runtime.stateFor(agent, { create: true });
    if (!state || !message) return;
    const messageId = message.id ?? message.messageId;
    if (messageId) {
      if (state.seenMessageIds.has(messageId)) return;
      state.seenMessageIds.add(messageId);
    }
    const text = messageText(message);
    if (!text.trim()) return;
    state.lastActivityAt = Date.now();
    if (Number.isInteger(turn) && turn > state.turn) {
      state.turn = turn;
      state.bufferTurns += 1;
    }
    state.buffer.push({ role: 'user', content: text });
    if (state.buffer.length > 200) state.buffer.shift();
    if (config.deterministicRulesEnabled) {
      try {
        const matches = matchRules(text, ruleSet);
        if (matches.length > 0) runtime.captureFromRules(state, matches);
      } catch (error) {
        logger.warn?.(`atom-memory: rule matching failed: ${error.message}`);
      }
    }
  });

  ctx.on('agent/pre-step', async (payload, next) => {
    try {
      const state = runtime.stateFor(payload?.agent, { create: true });
      if (state) {
        if (Number.isInteger(payload.turn)) state.turn = payload.turn;
        if (Number.isInteger(payload.step)) state.step = payload.step;
        if (config.firstTurnPreinject && !state.preinjected && payload.step === 1) {
          const text = collectUserText(payload.messages);
          if (text) {
            const timeoutMs = Math.round(config.searchTimeoutSeconds * 1000) + 250;
            await Promise.race([runtime.preinject(state, text), sleep(timeoutMs)]);
          }
        }
      }
    } catch (error) {
      logger.warn?.(`atom-memory: pre-step hook failed: ${error.message}`);
    }
    return next();
  });

  ctx.on('agent/turn-stopping', async payload => {
    const state = runtime.stateFor(payload?.agent, { create: true });
    if (!state) return;
    if (Number.isInteger(payload.turn) && payload.turn > state.turn) {
      state.turn = payload.turn;
      state.bufferTurns += 1;
    }
    await runtime.onTurnStopping(state);
    if (config.enableTaskEndHook && state.trace.length > 0) {
      void maybeTaskEnd(state);
    }
  });

  ctx.on('agent/disposed', payload => {
    const state = runtime.stateFor(payload?.agent);
    if (state) void runtime.onSessionEnd(state, 'session-end');
  });

  ctx.on('session/flush', async session => {
    const state = runtime.stateFor({ id: session?.id });
    if (!state || state.buffer.length === 0) return;
    await Promise.race([runtime.flush(state, 'flush'), sleep(3000)]);
  });

  ctx.on('tools/result', (exec, result) => {
    const state = runtime.stateFor(exec?.agent);
    if (!state) return;
    state.lastActivityAt = Date.now();
    state.trace.push(traceEntry(exec, result));
    if (state.trace.length > 20) state.trace.shift();
  });

  async function maybeTaskEnd(state) {
    try {
      await runtime.ensureBackend();
      const trace = state.trace.map(item => ({
        name: item.name,
        arguments: item.arguments,
        result: item.result,
      }));
      const description = state.statusLines.at(-1)?.text ?? `session ${state.agentId}`;
      await runtime.bridge.call(
        'add_lesson',
        {
          task_context: {
            task_id: `${state.agentId}:${state.turn}`,
            task_type: 'chat',
            description: description.slice(0, 500),
            outcome: 'success',
            trace,
          },
          background: true,
          scope: runtime.scope,
        },
        config.bridgeRequestTimeoutMs,
      );
      if (config.enableProceduralOnSuccess && trace.length > 0) {
        await runtime.bridge.call(
          'add_procedural',
          { trace, success: true, background: true, scope: runtime.scope },
          config.bridgeRequestTimeoutMs,
        );
      }
      runtime.status(state, '回合任务结束：已入队经验教训（与程序性记忆）。');
    } catch (error) {
      logger.warn?.(`atom-memory: task-end hook failed: ${error.message}`);
    }
  }

  // ---- settings page transport (§13) -----------------------------------
  if (config.settingsTabEnabled) {
    ctx.inject(['connection'], scope => {
      const handler = createSettingsHandler({ runtime, config, logger });
      scope.effect(
        () =>
          scope.connection.fetch.register({
            path: ROUTE_PATH,
            methods: ['GET', 'HEAD', 'POST'],
            requestBody: 'buffered',
            fetch: handler,
          }),
        'atom-memory: settings route',
      );
    });
  }

  logger.info?.(
    `atom-memory: active (prompts=${config.promptVersion}, rules=${ruleSet.rules.length}, ` +
      `settings=${config.settingsTabEnabled ? 'on' : 'off'}, scope=${config.tenantId}/${config.userId})`,
  );
}
