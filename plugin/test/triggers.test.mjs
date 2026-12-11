/**
 * The four triggers, as pure functions.
 *
 * What is worth testing here is the selection, not the plumbing: which messages belong to a turn,
 * which are excluded because they are process context, and which of the plugin's own messages must
 * never be mistaken for the user speaking. Each of those fails silently in production — a record
 * that quietly contains tool output looks fine in a file, and a nudge fired by the plugin's own
 * brief writes memory nobody asked for.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  BRIEF_MARKER,
  REMEMBER_MARKER,
  briefAlreadyVisible,
  conversationExcerpt,
  findRememberInstruction,
  isHumanMessage,
  messageText,
  messageOrigin,
  nudgeAlreadyVisible,
  rememberNudgeTarget,
  renderBrief,
  renderRememberNudge,
  shortId,
  turnExcerpt,
} from '../src/triggers.js';

/** A message the human typed. */
function human(id, text) {
  return { id, role: 'user', content: [{ type: 'text', text }], source: { kind: 'user' } };
}

/** A message the assistant wrote, with the reasoning and tool blocks a real one carries. */
function assistant(id, text, extra = []) {
  return { id, role: 'assistant', content: [{ type: 'text', text }, ...extra] };
}

/** A tool result: process context, never conversation. */
function toolResult(id, text) {
  return { id, role: 'tool', content: [{ type: 'text', text }], source: { kind: 'tool' } };
}

/** A message this plugin injected: `user` role, tagged so it is never mistaken for the human. */
function injected(id, text, form = 'brief') {
  return { id, role: 'user', content: [{ type: 'text', text }], source: { kind: 'atom-memory', form } };
}

// -------------------------------------------------------------------- messageText

test('only text blocks are conversation: reasoning and tool blocks are dropped', () => {
  const message = assistant('m1', '结论是可行的', [
    { type: 'reasoning', text: '先想一想……' },
    { type: 'tool_use', name: 'bash', input: { command: 'ls' } },
  ]);
  assert.equal(messageText(message), '结论是可行的');
});

test('a string content is accepted, because a test or a replay produces one', () => {
  assert.equal(messageText({ role: 'user', content: '  你好  ' }), '你好');
  assert.equal(messageText({ role: 'user', content: [{ type: 'image' }] }), '');
});

// -------------------------------------------------------------------- origin

test('a plugin message is not the human, even in the user role', () => {
  assert.equal(messageOrigin(injected('m1', '简报', 'brief')), 'atom-memory');
  assert.equal(isHumanMessage(injected('m1', '简报')), false);
  assert.equal(isHumanMessage(human('m2', '你好')), true);
  assert.equal(messageOrigin(assistant('m3', '好')), 'model');
});

// -------------------------------------------------------------------- 记住

test('an instruction is found at the start of a line, and the last one wins', () => {
  assert.equal(findRememberInstruction('记住：部署窗口定在周四晚八点'), '部署窗口定在周四晚八点');
  assert.equal(findRememberInstruction('记住 用 pnpm\n记住 用 npm'), '用 npm');
  assert.equal(findRememberInstruction('remember that the window is Thursday'), 'the window is Thursday');
});

test('ordinary prose is not an instruction', () => {
  assert.equal(findRememberInstruction('我记住了你的意思'), null);
  assert.equal(findRememberInstruction('记住：'), null);
  assert.equal(findRememberInstruction('记住：A'), null, 'one character is a heading, not an instruction');
  assert.equal(findRememberInstruction('这里没有要记住的东西'), null);
  assert.equal(findRememberInstruction(''), null);
});

test('the nudge targets the newest human instruction only, and never the plugin\'s own text', () => {
  const history = [
    human('m1', '记住：旧的约定'),
    assistant('m2', '好'),
    human('m3', '继续'),
    assistant('m4', '继续了'),
  ];
  // The newest human message is "继续", which asks for nothing: an old instruction must not
  // produce a nudge three turns later.
  assert.equal(rememberNudgeTarget(history), null);

  const withInstruction = [...history, human('m5', '记住：新的约定')];
  assert.deepEqual(rememberNudgeTarget(withInstruction), { instruction: '新的约定', messageId: 'm5' });
});

test('a brief that quotes a remembered instruction is not itself an instruction', () => {
  const history = [injected('m1', `${BRIEF_MARKER} project=demo -->\n记住：部署窗口定在周四`), assistant('m2', '好')];
  assert.equal(rememberNudgeTarget(history), null);
});

test('the nudge is rendered with a marker, the instruction verbatim, and the message it is for', () => {
  const text = renderRememberNudge('部署窗口定在周四晚八点', 'm7');
  assert.ok(text.startsWith(REMEMBER_MARKER));
  assert.ok(text.includes('for=m7'));
  assert.ok(text.includes('memory_add'));
  assert.ok(text.includes('「部署窗口定在周四晚八点」'));
});

test('a nudge already in the history is not sent again', () => {
  const delivered = injected('n1', `${REMEMBER_MARKER} for=m7 -->`, 'remember');
  assert.equal(nudgeAlreadyVisible([delivered], 'm7'), true);
  assert.equal(nudgeAlreadyVisible([delivered], 'm8'), false);
  assert.equal(nudgeAlreadyVisible([delivered], ''), false);
});

// -------------------------------------------------------------------- brief

test('a brief in the history is recognised by its marker or by its source form', () => {
  assert.equal(briefAlreadyVisible([human('m1', '你好'), injected('m2', `${BRIEF_MARKER} x`)]), true);
  assert.equal(briefAlreadyVisible([injected('m2', 'no marker here')]), true);
  assert.equal(briefAlreadyVisible([human('m1', '你好'), assistant('m2', '好')]), false);
});

// --------------------------------------------------------------- turn excerpt

test('a turn is the last human request and everything the assistant concluded after it', () => {
  const history = [
    human('m1', '上一轮的问题'),
    assistant('m2', '上一轮的回答'),
    toolResult('t1', 'ls 的输出'),
    human('m3', '本轮的要求'),
    toolResult('t2', 'grep 的输出'),
    assistant('m4', '本轮的结论'),
  ];
  assert.deepEqual(turnExcerpt(history), [
    { role: 'user', text: '本轮的要求' },
    { role: 'assistant', text: '本轮的结论' },
  ]);
});

test('a turn excerpt carries no tool results and none of the plugin\'s own messages', () => {
  const history = [
    human('m1', '做事'),
    injected('i1', '这是插件注入的简报', 'brief'),
    toolResult('t1', '很长的构建日志'),
    assistant('m2', '做完了'),
  ];
  const excerpt = turnExcerpt(history);
  assert.deepEqual(excerpt, [
    { role: 'user', text: '做事' },
    { role: 'assistant', text: '做完了' },
  ]);
});

test('a turn with only tool output records nothing', () => {
  assert.deepEqual(turnExcerpt([toolResult('t1', '日志'), assistant('m1', '')]), []);
});

test('both bounds apply, and the newest text is the text that survives', () => {
  const history = [human('m1', 'a'.repeat(50)), assistant('m2', 'b'.repeat(50)), assistant('m3', 'c'.repeat(50))];
  assert.equal(turnExcerpt(history, { maxMessages: 2, maxChars: 10_000 }).length, 2);
  const clipped = turnExcerpt(history, { maxMessages: 8, maxChars: 60 });
  const used = clipped.reduce((total, message) => total + message.text.length, 0);
  assert.ok(used <= 60, `used ${used}`);
  // The last message is the one kept whole: a ceiling that dropped the end would lose the
  // conclusion, which is the only part a resume needs.
  assert.ok(clipped.at(-1).text.startsWith('ccc'));
});

test('a history with no human message still yields the tail rather than nothing', () => {
  const excerpt = turnExcerpt([assistant('m1', '被工具调用触发的运行')]);
  assert.deepEqual(excerpt, [{ role: 'assistant', text: '被工具调用触发的运行' }]);
});

// -------------------------------------------------------------------- snapshot

test('a snapshot is the whole visible conversation, bounded, in reading order', () => {
  const history = [
    human('m1', '第一个要求'),
    assistant('m2', '第一个回答'),
    toolResult('t1', '日志'),
    human('m3', '第二个要求'),
    assistant('m4', '第二个回答'),
  ];
  assert.deepEqual(conversationExcerpt(history), [
    { role: 'user', text: '第一个要求' },
    { role: 'assistant', text: '第一个回答' },
    { role: 'user', text: '第二个要求' },
    { role: 'assistant', text: '第二个回答' },
  ]);
  // The bound keeps the newest messages, which is where the conversation actually stopped.
  assert.deepEqual(conversationExcerpt(history, { maxMessages: 2 }), [
    { role: 'user', text: '第二个要求' },
    { role: 'assistant', text: '第二个回答' },
  ]);
});

// -------------------------------------------------------------------- brief text

const BRIEF = {
  project: 'demo',
  active: { blocked: [{ fact_id: 'f_1', statement: '等 CI 通过', fact_type: 'blocker' }], ready: [{ fact_id: 'f_2', statement: '写迁移脚本', fact_type: 'plan' }] },
  recent: [{ fact_id: 'f_3', statement: '拆了迁移脚本', fact_type: 'progress' }],
  related: [{ fact_id: 'f_4', statement: '回填走后台任务', fact_type: 'decision', via: 'refines', from: 'f_3' }],
  checkpoint: { fact_id: 'f_5', statement: '检查点 demo 会话sess-1 compaction 第2轮' },
  counts: { blocked: 1, ready: 1, recent: 1, related: 1 },
};

test('the brief has the four sections, in the order a session needs them', () => {
  const text = renderBrief({ project: 'demo', brief: BRIEF, at: '2026-12-11T07:00:00Z' });
  assert.ok(text.startsWith(`${BRIEF_MARKER} project=demo at=2026-12-11T07:00:00Z -->`));
  const order = ['### 活跃任务', '### 近期工作', '### 一跳上下文', '### 最新检查点'].map((heading) =>
    text.indexOf(heading),
  );
  assert.deepEqual([...order].sort((a, b) => a - b), order, 'sections must appear in order');
  assert.ok(text.includes('阻塞：等 CI 通过（blocker）'));
  assert.ok(text.includes('可做：写迁移脚本（plan）'));
  assert.ok(text.includes('经 refines，来自 f_3'));
});

test('empty sections are omitted, and an empty brief is no brief at all', () => {
  const text = renderBrief({
    project: 'demo',
    brief: { active: { blocked: [], ready: [] }, recent: [], related: [], checkpoint: null },
    at: 'now',
  });
  assert.equal(text, '', 'an empty frame on every startup trains the reader to skip the frame');
  const partial = renderBrief({
    project: 'demo',
    brief: { active: { blocked: [], ready: [] }, recent: [{ statement: '做了点事' }], related: [], checkpoint: null },
    at: 'now',
  });
  assert.ok(partial.includes('### 近期工作'));
  assert.ok(!partial.includes('### 活跃任务'));
});

test('a session id is shortened for a log line without losing its identity', () => {
  assert.equal(shortId('session-0d7f26a3-64b3'), '0d7f26a3');
  assert.equal(shortId(''), 'session');
});
