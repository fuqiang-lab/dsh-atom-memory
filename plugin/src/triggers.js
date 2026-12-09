/**
 * The three triggers, as ordinary functions over a message list.
 *
 * Nothing here imports DSH, opens a socket, or reads a marker file. Each function takes
 * messages and returns the text it would use, which is what lets a test assert *what would be
 * written* without a server, a model, or a timer.
 *
 * ## One decision that is easy to get wrong
 *
 * "Which messages belong to the span being written about" has three different answers:
 *
 * - the **startup brief** is about the past, and reads memory rather than the transcript;
 * - the **checkpoint** is about everything since the previous checkpoint, which after a
 *   compaction is only what survived it;
 * - **记住** is about one message, and only a message the *user* wrote.
 *
 * The third is the one that matters for correctness. DSH routes every plugin-injected message
 * through the same `user` role, tagged `source.kind`. A hook that matched text alone would fire
 * on its own brief, and a brief that happened to quote a remembered instruction would write
 * memory on every startup.
 */

import { normalizeProject } from './project.js';

/** Marker kept in a rendered checkpoint body, so a stored note is greppable by hook. */
export const CHECKPOINT_MARKER = '<!-- ams-checkpoint';

/** Roles whose text is conversation; anything else is framework noise for our purposes. */
const CONVERSATION_ROLES = new Set(['user', 'assistant']);

/**
 * Explicit-instruction detection.
 *
 * Anchored at the start of the message or of one of its lines, because "记住" appears in
 * ordinary prose ("我记住了你的意思") and firing on that would write memory nobody asked for.
 *
 * The remainder is capped at the next instruction line rather than running to the end of the
 * message: a message holding two instructions would otherwise hand the extractor one blob whose
 * first half is a stale decision the second half replaced.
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
 * Content is a block array in every real session; a string is accepted because that is what a
 * test (and some SDK paths) produce, not because the harness uses it.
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
 * role. Anything tagged with a non-``user`` kind is a plugin's own text — including our brief
 * and our confirmations, which are exactly the messages that must never be mistaken for an
 * instruction.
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
 * The *last* match wins. If a message says "记住 A" and later "记住 B", B is the correction,
 * and writing A would record a decision the user already replaced.
 */
export function findRememberInstruction(text) {
  if (typeof text !== 'string' || !text.trim()) return null;
  // Scanned backwards so the *last* instruction wins in one pass: a correction later in the
  // message is the user's final word, and writing the first would record a replaced decision.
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
 * The most recent instructions in a list of messages, newest last.
 *
 * Returns ``{ turn, instruction, messageId }`` per message that carries one. ``turn`` is the
 * number of human messages up to and including this one, which is the failure-safe key for
 * de-duplication: the same text in a later turn is a new instruction, and a retry inside one
 * turn is not.
 */
export function rememberInstructions(messages) {
  const out = [];
  let turn = 0;
  for (const message of messages || []) {
    if (!isHumanMessage(message)) continue;
    turn += 1;
    const instruction = findRememberInstruction(messageText(message));
    if (instruction) out.push({ turn, instruction, messageId: message.id ?? '' });
  }
  return out;
}

/**
 * The tail of a conversation as Markdown, bounded in both messages and characters.
 *
 * Newest-first selection, oldest-first output: the tail is taken from where the session
 * actually stopped, then rendered in reading order. A ceiling that truncated from the front
 * would drop the end of the conversation, which is the only part a resume needs.
 */
export function transcriptTail(messages, { maxMessages = 8, maxChars = 4000, skipIds = [] } = {}) {
  const skip = new Set(skipIds);
  const usable = (messages || []).filter((message) => {
    if (!message || !CONVERSATION_ROLES.has(message.role)) return false;
    if (message.id && skip.has(message.id)) return false;
    return messageText(message).length > 0;
  });
  const picked = [];
  let used = 0;
  for (let index = usable.length - 1; index >= 0; index -= 1) {
    if (picked.length >= maxMessages) break;
    const text = messageText(usable[index]);
    const room = maxChars - used;
    if (room <= 0) break;
    const clipped = text.length > room ? text.slice(text.length - room) : text;
    picked.unshift({ role: usable[index].role, text: clipped });
    used += clipped.length;
  }
  return picked
    .map(({ role, text }) => `**${role === 'user' ? '用户' : '助手'}**：${text}`)
    .join('\n\n');
}

/**
 * Count what a checkpoint decision needs, in one pass.
 *
 * ``humans`` counts user-authored messages, not DSH's turn counter: a turn is user ->
 * (assistant steps) -> user, and a compaction can split a DSH turn in half. The count that
 * matters for a resume is how many times the user spoke.
 */
export function summarise(messages) {
  let humans = 0;
  let chars = 0;
  let conversation = 0;
  for (const message of messages || []) {
    if (!message || !CONVERSATION_ROLES.has(message.role)) continue;
    const text = messageText(message);
    if (!text) continue;
    conversation += 1;
    chars += text.length;
    if (isHumanMessage(message)) humans += 1;
  }
  return { humans, chars, conversation, messages: (messages || []).length };
}

/**
 * Should a checkpoint be written now?
 *
 * ``reason`` is ``turn`` (the turn settled), ``threshold`` (the conversation grew) or
 * ``compaction`` (the context is about to be replaced). Only ``compaction`` is forced: the
 * other two are best effort and must never make a turn feel slow.
 *
 * The cooldown is counted in *human turns since the last checkpoint*, not in wall-clock time.
 * A session that sits idle has nothing new to record; a session that runs twelve turns in a
 * minute has twelve turns' worth. ``lastCheckpointTurn`` is the first turn allowed to write
 * again — the caller has already added ``minTurnGap`` — so this function only has to compare.
 */
export function shouldCheckpoint({ reason, messages, lastCheckpointTurn, turn, config }) {
  if (!config.enabled) return { write: false, why: 'disabled' };

  const { humans, chars } = summarise(messages);
  if (humans < 1) return { write: false, why: 'no user turn yet' };

  if (reason === 'compaction') return { write: true, why: 'compaction (forced)' };

  // `lastCheckpointTurn` is the first turn that may write again, not the turn that last wrote, so
  // a write at turn 1 with a gap of 2 leaves 3 as the next allowed turn. A session with no
  // checkpoint yet has no period to be inside of, which is why the first one is due immediately.
  const never = lastCheckpointTurn == null || lastCheckpointTurn === 0;
  const nextAllowed = never ? 0 : lastCheckpointTurn;
  const since = turn - nextAllowed;
  if (!never && turn < nextAllowed) {
    return { write: false, why: `cooldown (${turn} < ${nextAllowed})` };
  }
  if (reason === 'threshold' && chars >= config.thresholdChars) {
    return { write: true, why: `threshold (${chars} >= ${config.thresholdChars} chars)` };
  }
  if (reason === 'turn' && config.onTurn && (never || since >= config.turnEvery)) {
    return { write: true, why: never ? 'first checkpoint' : `periodic (every ${config.turnEvery} turns)` };
  }
  return { write: false, why: 'not due' };
}

/**
 * Render a checkpoint as Markdown, for an operator reading it or a session that ingests it
 * later. AMS composes and stores the note; this is the human-facing copy, and it is what the
 * ``checkpoint`` de-duplication and a future ingest both key on.
 */
export function renderCheckpoint({ project, sessionId, reason, note, tail, at }) {
  const fence = project ? normalizeProject(project) : '';
  return [
    `${CHECKPOINT_MARKER} project=${fence} session=${sessionId} reason=${reason} at=${at} -->`,
    `# 会话检查点 ${at}`,
    '',
    `- 项目：${fence || '(未设置)'}`,
    `- 触发：${reason}`,
    `- 会话：${sessionId}`,
    '',
    (note || '').trim() || '(本次检查点没有笔记)',
    tail && tail.trim() ? `\n---\n\n### 原文尾部（未压缩）\n\n${tail.trim()}\n` : '',
  ].join('\n');
}

/**
 * A stable sentence naming one checkpoint, for logs and for an operator comparing two.
 *
 * Not a fact statement — AMS composes the fact it stores, and its signature is AMS's to choose.
 * This one exists so the plugin's log line and any rendered copy agree about identity.
 */
export function checkpointSignature({ project, sessionId, reason, humans }) {
  return `检查点 ${project ? normalizeProject(project) : '(未设置)'} 会话${shortId(sessionId)} ${reason} 第${humans}轮`;
}

/** The first eight characters of a session id: enough to tell sessions apart in a log. */
export function shortId(sessionId) {
  return String(sessionId ?? '').replace(/^session-/, '').slice(0, 8) || 'session';
}

/**
 * Assemble the startup brief.
 *
 * ``recall`` and ``nextStep`` are the two tool payloads as AMS returns them. Every section is
 * omitted when empty, and the whole block when all are: an empty frame on every startup trains
 * the model to skip the frame, which is worse than no frame at all.
 */
export function renderBrief({ project, recall, nextStep, at }) {
  const sections = [];
  const facts = Array.isArray(recall?.facts) ? recall.facts : [];
  const context = typeof recall?.context === 'string' ? recall.context.trim() : '';

  if (facts.length && context) {
    sections.push(`### 相关记忆\n\n${context}`);
  }
  const coverage = typeof recall?.coverage_line === 'string' ? recall.coverage_line.trim() : '';
  if (coverage) sections.push(`### 覆盖范围\n\n${coverage}`);

  const contradictions = Array.isArray(recall?.contradictions) ? recall.contradictions : [];
  if (contradictions.length) {
    // Side by side, never arbitrated: invariant 5 gives the reader both and nobody picks.
    const rows = contradictions.map(
      (pair) => `- 「${pair.statement ?? pair.fact_id ?? '?'}」 与 「${pair.other_statement ?? pair.other_fact_id ?? '?'}」`,
    );
    sections.push(`### 未裁决的矛盾（并列，不择一）\n\n${rows.join('\n')}`);
  }

  const blocked = Array.isArray(nextStep?.blocked) ? nextStep.blocked : [];
  const ready = Array.isArray(nextStep?.ready) ? nextStep.ready : [];
  if (blocked.length) {
    sections.push(`### 卡住\n\n${blocked.map((fact) => `- ${describeFact(fact)}`).join('\n')}`);
  }
  if (ready.length) {
    sections.push(`### 可做\n\n${ready.map((fact) => `- ${describeFact(fact)}`).join('\n')}`);
  }

  if (!sections.length) return '';

  const fence = project ? normalizeProject(project) : '(未设置)';
  return [
    `<!-- ams-brief project=${fence} at=${at} -->`,
    `## 记忆简报（项目 ${fence}）`,
    '',
    '以下来自长期记忆，可能不完整或已过时；与当前对话冲突时以当前对话为准。',
    '',
    sections.join('\n\n'),
  ].join('\n');
}

/** One fact from a ``next_step`` payload, as a line a reader can act on. */
function describeFact(fact) {
  if (typeof fact === 'string') return fact;
  const statement = fact?.statement ?? fact?.fact_id ?? '?';
  const kind = fact?.fact_type ? `（${fact.fact_type}）` : '';
  return `${statement}${kind}`;
}

/**
 * What to tell the user after an explicit instruction was stored, or ``''`` when nothing was.
 *
 * The text names what was written. "记住了" without a paraphrase is indistinguishable from a
 * silent no-op, and the one failure a memory system cannot have is pretending it saved
 * something it did not.
 */
export function rememberConfirmation(stored) {
  const facts = (stored || []).filter((entry) => entry && (entry.fact_id || entry.statement));
  if (!facts.length) return '';
  const lines = facts.map((fact) => `- ${fact.statement ?? fact.fact_id}`);
  return `已记入长期记忆（${facts.length} 条）：\n${lines.join('\n')}`;
}