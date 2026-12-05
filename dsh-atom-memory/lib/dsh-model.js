/**
 * Host-side fact extraction through DSH's own model (design §5.1 步骤 1).
 *
 * AMS normally extracts facts with its configured side LLM over HTTP. When the
 * user configures no side endpoint, the plugin uses the model DSH is already
 * set up with: `ctx.llm` plus `ctx.agentDefaultModel`. That keeps account-based
 * routes (OAuth, no base URL, no API key) usable, and it means "留空" still
 * gets real extraction instead of the offline heuristic line splitter.
 *
 * The system prompt mirrors `src/ams/memories/extract.py` so both extraction
 * paths produce the same shape of atomic fact; the bounds (1000 chars per fact,
 * 50 facts per batch) mirror the AMS gate as well.
 */

import { randomUUID } from 'node:crypto';

/** Extraction instruction sent to the DSH model; kept in step with AMS. */
export const FACT_EXTRACTION_SYSTEM = [
  '你是 Agent 记忆系统的原子事实抽取器。只输出 JSON，不要解释。',
  '',
  '任务：从对话中抽取值得长期保存的**新原子事实**。',
  '',
  '规则：',
  '1. ADD-only：只输出文本中出现的、可复用的事实，不推断、不补全、不合并。',
  '2. 一事一条：每条只陈述一个不可再分的单一事实；含"和/且/同时"的两件事必须拆成两条。',
  '3. 独立自包含：单看这一条就能理解，不用"他""那个""上面说的"等依赖上下文的指代。',
  '4. 只保留长期有效的信息：偏好、身份、约定、配置、事实性结论。',
  '5. 丢弃：寒暄与客套（"好的""谢谢"）、临时状态（"正在加载"）、提问、**指令与请求**',
  '   （"提交并推送""帮我改一下"）、**系统或工具产生的通知**（审批策略变更、系统提醒、',
  '   环境声明）、重复表述、以及对未来的计划之外的推测。',
  '6. 用户只是在催prompt、确认或指派任务时，输出空数组——这类内容不是记忆。',
  '',
  '输出格式（严格）：',
  '{"facts": ["用户对花生过敏", "用户的项目代号是 Apollo"]}',
  '',
  '没有值得保存的事实时输出：{"facts": []}',
].join('\n');

/** Per-fact character cap; matches AMS `MAX_FACT_CHARS`. */
export const MAX_FACT_CHARS = 1000;

/** Per-call fact cap; matches AMS `MAX_FACTS_PER_CALL`. */
export const MAX_FACTS_PER_CALL = 50;

/** Strip a ```json fence the model may wrap its answer in. */
function stripFence(text) {
  const trimmed = String(text ?? '').trim();
  if (!trimmed.startsWith('```')) return trimmed;
  const lines = trimmed.split(/\r?\n/u);
  if (lines[0]?.startsWith('```')) lines.shift();
  if (lines.at(-1)?.trim().startsWith('```')) lines.pop();
  return lines.join('\n').trim();
}

/** Read `facts` out of the model's JSON answer; throws on an unusable shape. */
export function parseFacts(text) {
  const raw = stripFence(text);
  if (!raw) return [];
  let payload;
  try {
    payload = JSON.parse(raw);
  } catch {
    // A model that ignores the JSON contract may still have emitted one array.
    const match = raw.match(/\{[\s\S]*\}/u);
    if (!match) throw new Error('抽取模型没有返回 JSON');
    payload = JSON.parse(match[0]);
  }
  const items = Array.isArray(payload) ? payload : payload?.facts;
  if (!Array.isArray(items)) throw new Error('抽取结果缺少 facts 数组');
  const facts = [];
  const seen = new Set();
  for (const item of items) {
    const fact = typeof item === 'string' ? item.trim() : '';
    if (!fact || fact.length > MAX_FACT_CHARS) continue;
    const key = fact.replace(/\s+/gu, ' ').toLocaleLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    facts.push(fact);
    if (facts.length >= MAX_FACTS_PER_CALL) break;
  }
  return facts;
}

/** Render buffered user messages as the extraction conversation. */
export function conversationOf(messages) {
  return (Array.isArray(messages) ? messages : [])
    .map(message => `user: ${String(message?.content ?? message).trim()}`)
    .filter(line => line.length > 'user: '.length)
    .join('\n');
}

/**
 * Build the DSH-model extractor.
 * @param {object} options
 * @param {() => any} options.getLlm returns `ctx.llm` once available
 * @param {() => ({provider: string, model: string} | null)} options.getDefaultModel
 * @param {object} options.logger
 * @param {number} [options.timeoutMs]
 * @param {number} [options.maxTokens]
 */
export function createDshExtractor({ getLlm, getDefaultModel, logger, timeoutMs = 30000, maxTokens = 1024 }) {
  function selection() {
    const chosen = getDefaultModel?.();
    if (!chosen?.provider || !chosen?.model) return null;
    return { provider: String(chosen.provider), model: String(chosen.model) };
  }

  return {
    /** Whether DSH can serve as the extraction model right now. */
    available() {
      return Boolean(getLlm?.()) && selection() !== null;
    },

    /** The model actually used, for the settings page and diagnostics. */
    describe() {
      return selection();
    },

    /**
     * Run one extraction prompt and return the atomic facts.
     * @param {{ system?: string, user: string }} request
     * @returns {Promise<string[]>}
     */
    async extract({ system = FACT_EXTRACTION_SYSTEM, user }) {
      const llm = getLlm?.();
      const route = selection();
      if (!llm || !route) throw new Error('DSH 默认模型不可用');
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), Math.max(1000, timeoutMs));
      timer.unref?.();
      try {
        const prepared = await llm.prepareCall(
          { provider: route.provider, model: route.model, maxTokens },
          controller.signal,
        );
        const message = {
          id: randomUUID(),
          role: 'user',
          content: [{ type: 'text', text: user }],
          source: { kind: 'atom-memory-extraction' },
        };
        let text = '';
        let failure = null;
        for await (const chunk of prepared.stream({
          ...prepared.config,
          messages: [message],
          system,
          signal: controller.signal,
        })) {
          if (chunk?.type === 'text-delta' && typeof chunk.text === 'string') text += chunk.text;
          else if (chunk?.type === 'finish' && chunk.reason?.kind === 'error') {
            failure = chunk.reason.failure ?? null;
          }
        }
        if (failure) throw new Error(failure.message ?? '抽取模型返回错误');
        return parseFacts(text);
      } catch (error) {
        logger?.warn?.(`atom-memory: DSH 抽取调用失败（${route.provider}/${route.model}）：${error.message}`);
        throw error;
      } finally {
        clearTimeout(timer);
      }
    },
  };
}
