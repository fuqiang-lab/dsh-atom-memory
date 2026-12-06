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
  '2. 一事一条，按**主体**归并：每条以「主语 + 一个属性或动作」为单位。区分主体——同一主体',
  '   的同一件事写成一条完整陈述，不切碎；不同主体的两件事才拆开。两个反例必须避免：',
  '   - 错（切碎同一主体）：同一段 agent 预设描述被拆成「角色定位是研究助理」「服务于文献查新」',
  '     「服务于实验设计」三条；',
  '   - 错（拼合不同主体）：把「审批策略已变更」和「作用域未生效」合成一条。',
  '3. 独立自包含：单看这一条就能理解，不用「他」「那个」「上面说的」等依赖上下文的指代。',
  '4. 只保留长期有效且**不可重新获得**的信息：用户的偏好、身份、约定、硬性约束、决策及',
  '   其理由、事实性结论。',
  '5. 丢弃（命中任一条即不输出）：',
  '   - 寒暄与客套、致谢、确认、提问、催办；',
  '   - 临时状态、一次性操作指令（「只读核查」「不要改文件」「提交并推送」）；',
  '   - 系统通知、环境声明、审批策略变更、工具报错与系统侧观察；',
  '   - 可一条命令或一次文件读取重新获得的内容：绝对路径、端口、行号、文件清单、',
  '     配置字面量、模型维度、版本号；',
  '   - 已经写在项目文件里的成段内容（agent 预设的提示词措辞、配置文件名、preset id）。',
  '     这类只存指针，例如「科研模式的写作约束以 cordis.patch.yml 为唯一来源」；',
  '   - 重复表述、无证据的推测。',
  '6. 可重新获得判据：写入前自问「能否用一次 ls / read / curl 拿回来？」能，就不写。',
  '7. 断言即证据：把「某处存在缺陷」「作用域没生效」这类待办或假设写成待办，不要写成既成',
  '   事实；无法核实时不加断言。',
  '8. 用户只是在催 prompt、确认或指派任务时，输出空数组——这类内容不是记忆。',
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
