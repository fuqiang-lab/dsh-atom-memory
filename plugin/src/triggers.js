/**
 * The four triggers, as ordinary functions over a message list.
 *
 * Nothing here imports DSH, opens a socket, or reads a marker file. Each function takes
 * messages and returns the text it would send, which is what lets a test assert *what would be
 * written* without a server, a model, or a timer.
 *
 * ## One decision that is easy to get wrong
 *
 * "Which messages belong to the span being recorded" has four different answers:
 *
 * - the **startup brief** is about the past, and reads memory rather than the transcript;
 * - a **turn record** is one human request and what the assistant concluded after it;
 * - a **snapshot** is everything still visible, because compaction is about to remove it;
 * - a **记住 nudge** is about one message, and only a message the *user* wrote.
 *
 * The last is the one that matters for correctness. DSH routes every plugin-injected message
 * through the same `user` role, tagged `source.kind`. A hook that matched text alone would fire
 * on its own brief, and a brief that happened to quote a remembered instruction would write
 * memory on every startup.
 *
 * ## What a record deliberately leaves out
 *
 * Tool calls, their results, reasoning blocks and framework messages are excluded by role and by
 * block type, not by a filter someone has to remember to update. A tool result is reproducible
 * from the repository; a sentence is not. The record keeps the second kind.
 */

import { normalizeProject } from './project.js';

/** Marker a rendered brief carries, so a re-injection can be recognised in the history. */
export const BRIEF_MARKER = '<!-- ams-brief';

/** Marker a 记住 nudge carries. Never a user instruction, and never recorded as one. */
export const REMEMBER_MARKER = '<!-- ams-remember';

/** Roles whose text is conversation; anything else is framework noise for our purposes. */
const CONVERSATION_ROLES = new Set(['user', 'assistant']);

/**
 * Explicit-instruction detection.
 *
 * Anchored at the start of the message or of one of its lines, because "记住" appears in ordinary
 * prose ("我记住了你的意思") and firing on that would nudge the model about a request nobody made.
 *
 * The remainder is capped at the next instruction line rather than running to the end of the
 * message: a message holding two instructions would otherwise hand the model one blob whose first
 * half is a stale decision the second half replaced.
 */
const REMEMBER_PATTERNS = [
  /(?:^|\n)[ \t]*(?:请|帮我|麻烦)?记住\s*[:：,，]?[ \t]*(?<body>(?:(?!\n[ \t]*(?:请|帮我|麻烦)?记住)[\s\S])*)/u,
  /(?:^|\n)[ \t]*(?:please\s+)?remember(?:\s+that)?\s*[:：,，]?[ \t]*(?<body>(?:(?!\n[ \t]*(?:please\s+)?remember)[\s\S])*)/iu,
];

/** ``remember:`` with an empty remainder is a heading, not an instruction worth storing. */
const MIN_INSTRUCTION_CHARS = 2;

/**
 * The text of one message, joined from its text blocks.
 *
 * Only ``text`` blocks: an assistant message carries its reasoning and its tool calls as other
 * block types, and that is the exclusion this file promises — a filter over block types cannot
 * silently start including them.
 */
export function messageText(message) {
  if (!message) return '';
  const content = message.content;
  if (typeof content === 'string') return content.trim();
  if (!Array.isArray(content)) return '';
  return content
    .filter((block) => block && block.type === 'text' && typeof block.text === 'string')
    .map((block) => block.text)
    .join('\n')
    .trim();
}

/**
 * What a message is: the user, the assistant, or a plugin.
 *
 * The `source.kind` tag is the only trustworthy answer. ``source`` is absent for assistant
 * messages and for anything constructed without one (tests, replays), and those are decided by
 * role. Anything tagged with a non-``user`` kind is a plugin's own text — including our brief and
 * our nudges, which are exactly the messages that must never be mistaken for an instruction.
 */
export function messageOrigin(message) {
  const kind = message?.source?.kind;
  if (typeof kind === 'string' && kind.length > 0) return kind;
  return message?.role === 'assistant' ? 'model' : 'unknown';
}

/** Is this a message the human typed? */
export function isHumanMessage(message) {
  return message?.role === 'user' && messageOrigin(message) === 'user';
}

/**
 * Pull the instruction out of a user message, or return ``null``.
 *
 * The *last* match wins. If a message says "记住 A" and later "记住 B", B is the correction, and
 * nudging about A would store a decision the user already replaced.
 */
export function findRememberInstruction(text) {
  if (typeof text !== 'string' || !text.trim()) return null;
  for (const pattern of REMEMBER_PATTERNS) {
    const flags = pattern.flags.includes('g') ? pattern.flags : `${pattern.flags}g`;
    const matches = [...text.matchAll(new RegExp(pattern.source, flags))];
    for (let index = matches.length - 1; index >= 0; index -= 1) {
      const remainder = (matches[index].groups?.body ?? matches[index][1] ?? '').trim();
      if (remainder.length >= MIN_INSTRUCTION_CHARS) return remainder;
    }
  }
  return null;
}

/**
 * The newest human instruction in the visible history, if it is still unanswered.
 *
 * Returns ``{instruction, messageId}`` or ``null``. Only the *last* human message is examined: an
 * instruction from three turns ago was either handled by the model then, or the user has moved
 * on, and re-nudging about it is how a nudge becomes noise.
 */
export function rememberNudgeTarget(messages) {
  const history = Array.isArray(messages) ? messages : [];
  for (let index = history.length - 1; index >= 0; index -= 1) {
    const message = history[index];
    if (message?.role !== 'user') continue;
    if (!isHumanMessage(message)) continue;
    const instruction = findRememberInstruction(messageText(message));
    return instruction ? { instruction, messageId: message.id ?? '' } : null;
  }
  return null;
}

/** Has a brief already been injected into this history? A resumed session keeps its own. */
export function briefAlreadyVisible(messages) {
  for (const message of Array.isArray(messages) ? messages : []) {
    if (message?.source?.kind === 'atom-memory' && message?.source?.form === 'brief') return true;
    if (messageText(message).includes(BRIEF_MARKER)) return true;
  }
  return false;
}

/** Has the nudge for this message already been injected? */
export function nudgeAlreadyVisible(messages, messageId) {
  if (!messageId) return false;
  for (const message of Array.isArray(messages) ? messages : []) {
    if (message?.source?.kind !== 'atom-memory') continue;
    if (message?.source?.form !== 'remember') continue;
    if (message?.source?.forMessage === messageId) return true;
    if (String(messageText(message)).includes(messageId)) return true;
  }
  return false;
}

/**
 * One turn: the human request and the assistant's answer to it.
 *
 * Taken from the *last* human message onwards, because a turn is one request and its answer;
 * anything before that belongs to a turn already recorded. The assistant messages after it are the
 * conclusion, which is the part a later session cannot reconstruct.
 *
 * Bounded newest-first and then reversed: the tail is where the turn actually stopped, so a
 * ceiling that truncated from the front would keep the greeting and drop the decision.
 */
export function turnExcerpt(messages, { maxMessages = 8, maxChars = 4000 } = {}) {
  const conversation = conversationOf(messages);
  if (!conversation.length) return [];
  let start = -1;
  for (let index = conversation.length - 1; index >= 0; index -= 1) {
    if (conversation[index].role === 'user') {
      start = index;
      break;
    }
  }
  // No human message at all (a run started by a tool, or a resumed surface): record the tail
  // rather than nothing, because the alternative is losing the only conversation there was.
  return bounded(start < 0 ? conversation : conversation.slice(start), { maxMessages, maxChars });
}

/** Everything still visible, for the copy a compaction is about to make necessary. */
export function conversationExcerpt(messages, { maxMessages = 20, maxChars = 12_000 } = {}) {
  return bounded(conversationOf(messages), { maxMessages, maxChars });
}

/** The conversation messages of a history, oldest first, with text the human or model wrote. */
function conversationOf(messages) {
  const out = [];
  for (const message of Array.isArray(messages) ? messages : []) {
    if (!message || !CONVERSATION_ROLES.has(message.role)) continue;
    // A user-role message this plugin injected is not something the human said.
    if (message.role === 'user' && !isHumanMessage(message)) continue;
    const text = messageText(message);
    if (!text) continue;
    out.push({ role: message.role, text, id: message.id ?? '' });
  }
  return out;
}

/** Keep the newest of ``list`` within both bounds, then return it in reading order. */
function bounded(list, { maxMessages, maxChars }) {
  const picked = [];
  let used = 0;
  for (let index = list.length - 1; index >= 0; index -= 1) {
    if (picked.length >= maxMessages) break;
    const room = maxChars - used;
    if (room <= 0) break;
    const { role, text } = list[index];
    const clipped = text.length > room ? text.slice(0, room) : text;
    picked.unshift({ role, text: clipped });
    used += clipped.length;
  }
  return picked;
}

/**
 * Assemble the startup brief.
 *
 * ``brief`` is the ``hook_brief`` payload as AMS returns it. Every section is omitted when empty
 * and the whole block when all are: an empty frame on every startup trains the model to skip the
 * frame, which is worse than no frame at all.
 *
 * Sections are the four the session needs, in the order it needs them: what is open, what happened
 * lately, what those are attached to, and the last thing a compaction wrote down.
 */
export function renderBrief({ project, brief, at }) {
  const sections = [];
  const active = brief?.active ?? {};
  const tasks = [
    ...(active.blocked ?? []).map((fact) => `- 阻塞：${describeFact(fact)}`),
    ...(active.ready ?? []).map((fact) => `- 可做：${describeFact(fact)}`),
  ];
  if (tasks.length) sections.push(`### 活跃任务\n\n${tasks.join('\n')}`);

  const recent = Array.isArray(brief?.recent) ? brief.recent : [];
  if (recent.length) {
    sections.push(`### 近期工作\n\n${recent.map((fact) => `- ${describeFact(fact)}`).join('\n')}`);
  }

  const related = Array.isArray(brief?.related) ? brief.related : [];
  if (related.length) {
    const rows = related.map(
      (fact) => `- ${describeFact(fact)}（经 ${fact.via ?? '关联'}，来自 ${fact.from ?? '?'}）`,
    );
    sections.push(`### 一跳上下文\n\n${rows.join('\n')}`);
  }

  const checkpoint = brief?.checkpoint;
  if (checkpoint && (checkpoint.statement || checkpoint.fact_id)) {
    sections.push(`### 最新检查点\n\n- ${checkpoint.statement ?? checkpoint.fact_id}`);
  }

  if (!sections.length) return '';

  const fence = project ? normalizeProject(project) : '(未设置)';
  return [
    `${BRIEF_MARKER} project=${fence} at=${at} -->`,
    `## 记忆简报（项目 ${fence}）`,
    '',
    '以下来自长期记忆，可能不完整或已过时；与当前对话冲突时以当前对话为准。',
    '',
    sections.join('\n\n'),
  ].join('\n');
}

/**
 * What to say to the model when the user asks for something to be remembered.
 *
 * The write is the model's own ``memory_add`` call, not ours: the tool describes the behaviour,
 * keeps the attribution with the caller that asserted it, and puts the instruction in the model's
 * own words rather than in a heuristic's. This text exists because the trigger — the user saying
 * 记住 — is visible to the hook, and the hook is where "now" is known.
 */
export function renderRememberNudge(instruction, messageId) {
  return [
    `${REMEMBER_MARKER} for=${messageId || 'unknown'} -->`,
    '用户刚刚要求记住一件事。请调用 `memory_add` 把它写入长期记忆，`instruction` 用用户的原话',
    '（不要改写、不要拆成条目，抽取由记忆系统完成）：',
    '',
    `「${instruction.trim()}」`,
  ].join('\n');
}

/** One fact from a brief section, as a line a reader can act on. */
function describeFact(fact) {
  if (typeof fact === 'string') return fact;
  const statement = fact?.statement ?? fact?.fact_id ?? '?';
  const kind = fact?.fact_type ? `（${fact.fact_type}）` : '';
  return `${statement}${kind}`;
}

/** The first eight characters of a session id: enough to tell sessions apart in a log. */
export function shortId(sessionId) {
  return String(sessionId ?? '').replace(/^session-/, '').slice(0, 8) || 'session';
}
