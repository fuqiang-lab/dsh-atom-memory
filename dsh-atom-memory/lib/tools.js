/**
 * LLM-facing memory tools (design §3.1, §3.2).
 *
 * Only three tools are exposed. `add_lesson` / `add_procedural` stay behind
 * lifecycle hooks so the model cannot start lesson generation mid-conversation.
 */

const ATTRIBUTIONS = ['user', 'agent', 'external'];

function asStringArray(value) {
  if (!Array.isArray(value)) return [];
  return value.map(item => String(item ?? '').trim()).filter(Boolean);
}

function textBlock(text) {
  return [{ type: 'text', text }];
}

const MEMORY_ADD_OUTPUT = {
  type: 'object',
  properties: {
    status: { type: 'string', description: 'accepted / skipped' },
    job_id: { type: 'string', description: '异步任务标识，可能为空' },
    note: { type: 'string' },
  },
};

const MEMORY_SEARCH_OUTPUT = {
  type: 'object',
  properties: {
    memories: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' },
          data: { type: 'string' },
          score: { type: 'number' },
          type: { type: 'string' },
          already_injected: { type: 'boolean' },
        },
      },
    },
    degraded: { type: 'array', items: { type: 'string' } },
    cached: { type: 'boolean' },
    stale: { type: 'boolean' },
    error: { type: 'string' },
    hint: { type: 'string' },
  },
};

const MEMORY_FORGET_OUTPUT = {
  type: 'object',
  properties: {
    memory_id: { type: 'string' },
    status: { type: 'string' },
    retention_until: { type: 'string' },
    error: { type: 'string' },
    hint: { type: 'string' },
  },
};

/**
 * @param {import('./runtime.js').MemoryRuntime} runtime
 */
export function buildToolDefinitions(runtime) {
  return [
    {
      name: 'memory_add',
      description:
        '将值得长期保存的事实写入记忆。写入是异步的，返回 accepted 表示已入队，数秒后可通过 memory_search 检索到。不要在写入后立即依赖它。',
      parameters: {
        type: 'object',
        properties: {
          facts: {
            type: 'array',
            items: { type: 'string' },
            description: '原子事实列表，每条一句话，遵循一事一条',
          },
          attributed_to: {
            type: 'string',
            enum: ATTRIBUTIONS,
            description: '事实的归属方',
          },
        },
        required: ['facts', 'attributed_to'],
        additionalProperties: false,
      },
      output: {
        schema: MEMORY_ADD_OUTPUT,
        render(_args, value) {
          const status = value?.status ?? 'accepted';
          const job = value?.job_id ? `（${value.job_id}）` : '';
          return textBlock(
            `${status === 'accepted' ? '已接受写入' : status}${job}。写入是异步的，数秒后才可检索；本次会话中不要假设该记忆已可被 memory_search 命中。`,
          );
        },
      },
      async execute(args, exec) {
        const state = runtime.stateFor(exec.agent, { create: true });
        if (!state) {
          return { status: 'skipped', note: '当前调用不在会话上下文中，未写入。' };
        }
        const facts = asStringArray(args?.facts).slice(0, 20);
        if (facts.length === 0) {
          return { status: 'skipped', note: 'facts 为空，未写入。' };
        }
        const attribution = ATTRIBUTIONS.includes(args?.attributed_to)
          ? args.attributed_to
          : 'user';
        const result = await runtime.addFacts(state, facts, {
          attributedTo: attribution,
          source: 'auto',
          reason: 'memory_add',
        });
        const value = {
          status: 'accepted',
          note:
            '写入已接受，将在数秒内可检索。本次会话中不要假设该记忆已可被 memory_search 命中。',
        };
        if (result.job_id) value.job_id = result.job_id;
        return value;
      },
    },

    {
      name: 'memory_search',
      description:
        '检索与当前对话相关的长期记忆。返回按相关性排序的记忆列表。同一会话中相同查询的结果会被缓存，重复查询不会增加延迟。',
      parameters: {
        type: 'object',
        properties: {
          query: {
            type: 'string',
            description: '检索查询，建议用当前用户消息或话题关键词',
          },
          max_results: {
            type: 'integer',
            description: '最多返回条数，默认 10（上限 20）',
            default: 10,
          },
        },
        required: ['query'],
        additionalProperties: false,
      },
      output: {
        schema: MEMORY_SEARCH_OUTPUT,
        render(_args, value) {
          if (value?.error) {
            return textBlock(`记忆检索不可用：${value.error}。${value.hint ?? ''}`);
          }
          const memories = Array.isArray(value?.memories) ? value.memories : [];
          if (memories.length === 0) {
            return textBlock('没有检索到相关记忆。');
          }
          const lines = memories.map(memory => {
            const injected = memory.already_injected ? '（已预注入）' : '';
            return `- [${memory.id}] ${memory.data}${injected}`;
          });
          const degraded = value?.degraded?.length
            ? `\n注意：部分检索路径降级（${value.degraded.join(', ')}），结果可能不完整。`
            : '';
          const stale = value?.stale ? '\n注意：本次为超时后的上一次结果，可能过期。' : '';
          return textBlock(`${lines.join('\n')}${degraded}${stale}`);
        },
      },
      async execute(args, exec) {
        const state = runtime.stateFor(exec.agent, { create: true });
        if (!state) {
          return { error: 'no_session', hint: '当前调用不在会话上下文中' };
        }
        const query = String(args?.query ?? '').trim();
        if (!query) return { error: 'bad_request', hint: 'query 不得为空' };
        const maxResults = Number.isInteger(args?.max_results)
          ? Math.min(Math.max(args.max_results, 1), 20)
          : 10;
        return runtime.search(state, query, maxResults);
      },
    },

    {
      name: 'memory_forget',
      description:
        '删除指定的记忆。仅在用户明确要求忘记某件事时调用。删除不可逆（AMS 保留期内可恢复）。',
      parameters: {
        type: 'object',
        properties: {
          memory_id: { type: 'string', description: '要删除的记忆 ID' },
        },
        required: ['memory_id'],
        additionalProperties: false,
      },
      output: {
        schema: MEMORY_FORGET_OUTPUT,
        render(_args, value) {
          if (value?.error) {
            return textBlock(`删除失败：${value.hint ?? value.error}`);
          }
          return textBlock(`已删除 ${value.memory_id}。后续检索不会再返回该记忆。`);
        },
      },
      async execute(args, exec) {
        const state = runtime.stateFor(exec.agent, { create: true });
        const memoryId = String(args?.memory_id ?? '').trim();
        if (!memoryId) return { error: 'bad_request', hint: 'memory_id 不得为空' };
        try {
          const result = await runtime.forget(state, memoryId);
          const value = {
            memory_id: result.memory_id ?? memoryId,
            status: result.status ?? 'forgotten',
          };
          if (result.retention_until) value.retention_until = result.retention_until;
          return value;
        } catch (error) {
          return {
            error: error.code === 'InvalidScopeError' ? 'invalid_scope' : 'storage_unavailable',
            hint:
              error.code === 'InvalidScopeError'
                ? '无法删除，请确认权限。'
                : '记忆暂不可用，请稍后重试。',
          };
        }
      },
    },
  ];
}
