/**
 * The trigger decisions, tested as decisions.
 *
 * These functions take messages and return text, so the tests assert *what would be written*
 * without a server, a model or a timer — which is the only way to pin the parts that are easy
 * to get subtly wrong: whose message counts as an instruction, what a cooldown means, and
 * whether an empty brief is emitted.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  checkpointSignature,
  findRememberInstruction,
  isHumanMessage,
  messageOrigin,
  rememberConfirmation,
  rememberInstructions,
  renderBrief,
  renderCheckpoint,
  shouldCheckpoint,
  summarise,
  transcriptTail,
} from '../src/triggers.js';

/** A message as DSH stores it: a role, a block array, and a source tag. */
function msg(role, text, { kind, id } = {}) {
  return {
    ...(id ? { id } : {}),
    role,
    content: [{ type: 'text', text }],
    ...(kind ? { source: { kind } } : {}),
  };
}

const human = (text, id) => msg('user', text, { kind: 'user', id });
const assistant_ = (text) => msg('assistant', text);
const injected = (text, form = 'brief') => msg('user', text, { kind: 'atom-memory', form });

// ------------------------------------------------------------------- origin

test('a message from the human is the only one that counts as an instruction', () => {
  assert.equal(messageOrigin(human('记住：周四上线')), 'user');
  assert.equal(isHumanMessage(human('记住：周四上线')), true);

  // The plugin's own brief is a `user`-role message. Mistaking it for an instruction would
  // re-write memory on every startup, which is the failure this whole distinction exists for.
  assert.equal(messageOrigin(injected('记住：周四上线')), 'atom-memory');
  assert.equal(isHumanMessage(injected('记住：周四上线')), false);

  assert.equal(isHumanMessage(assistant_('记住了')), false);
});

test('a message with no source is decided by its role, and never treated as the human', () => {
  // `source` is absent on assistant messages and on anything built without one. An untagged
  // user message is unknown provenance, and unknown is not "the user said it".
  assert.equal(messageOrigin(assistant_('hi')), 'model');
  assert.equal(messageOrigin(msg('user', 'hi')), 'unknown');
  assert.equal(isHumanMessage(msg('user', 'hi')), false);
});

// --------------------------------------------------------------- the trigger

test('记住 is recognised in its ordinary forms', () => {
  assert.equal(findRememberInstruction('记住：部署窗口定在周四晚八点'), '部署窗口定在周四晚八点');
  assert.equal(findRememberInstruction('请记住：部署窗口定在周四晚八点'), '部署窗口定在周四晚八点');
  assert.equal(findRememberInstruction('remember: deploy on Thursday'), 'deploy on Thursday');
  assert.equal(
    findRememberInstruction('先说个事\n记住：部署窗口定在周四晚八点'),
    '部署窗口定在周四晚八点',
  );
});

test('prose that merely contains 记住 does not trigger', () => {
  // This is the whole reason the pattern is anchored: the conversational use is common.
  assert.equal(findRememberInstruction('我记住了你的意思'), null);
  assert.equal(findRememberInstruction('这条已经记住了吗？'), null);
  assert.equal(findRememberInstruction(''), null);
  assert.equal(findRememberInstruction(undefined), null);
});

test('a heading-like 记住 with nothing after it is not an instruction', () => {
  assert.equal(findRememberInstruction('记住：'), null);
  assert.equal(findRememberInstruction('记住。'), null);
});

test('the last instruction in a message wins', () => {
  // A correction later in the same message is the user's final word; writing the first would
  // record a decision that was already replaced.
  const text = '记住：窗口定在周三\n再想想\n记住：窗口改到周四';
  assert.equal(findRememberInstruction(text), '窗口改到周四');
});

test('instructions are found per human message, numbered by human turn', () => {
  const messages = [
    human('先看看代码'),
    human('记住：A 不要动'),
    assistant_('好的'),
    injected('记住：这是简报里的引用，不是用户说的'),
    human('记住：B 也记住'),
  ];
  const found = rememberInstructions(messages);
  // Two human messages precede the second instruction: the third message is the plugin's own
  // brief, and it is not a turn because the user did not write it.
  assert.deepEqual(
    found.map((item) => [item.turn, item.instruction]),
    [
      [2, 'A 不要动'],
      [3, 'B 也记住'],
    ],
  );
});

// ------------------------------------------------------------------ tail

test('the tail keeps the end of the conversation, in reading order', () => {
  const messages = [
    human('第一句'),
    assistant_('回答一'),
    human('第二句'),
    assistant_('回答二'),
  ];
  const tail = transcriptTail(messages, { maxMessages: 2, maxChars: 4000 });
  assert.equal(tail, '**用户**：第二句\n\n**助手**：回答二');
});

test('a character ceiling truncates the front of one message, not the end of the conversation', () => {
  const messages = [human('a'.repeat(50)), assistant_('结尾很重要')];
  const tail = transcriptTail(messages, { maxMessages: 8, maxChars: 20 });
  // The newest message is preserved whole when it fits, and the older one is clipped from its
  // own beginning — a reader resuming the session needs where it stopped.
  assert.ok(tail.endsWith('结尾很重要'), tail);
  assert.ok(tail.startsWith('**用户**：'), tail);
  assert.ok(tail.split('a').join('').includes('结尾很重要'));
});

test('the tail skips framework messages and messages it is told to skip', () => {
  const messages = [
    { role: 'system', content: [{ type: 'text', text: 'system prompt' }] },
    human('用户说的'),
    human('这是简报', { } ),
    assistant_('回答'),
  ];
  const tail = transcriptTail(messages, { skipIds: [] });
  assert.ok(!tail.includes('system prompt'));

  const skipped = transcriptTail(
    [human('要跳过的', 'm1'), assistant_('保留的')],
    { skipIds: ['m1'] },
  );
  assert.equal(skipped, '**助手**：保留的');
});

// -------------------------------------------------------------- checkpoint

const checkpointConfig = {
  enabled: true,
  onTurn: false,
  turnEvery: 5,
  minTurnGap: 2,
  thresholdChars: 100,
};

test('compaction is a forced write and turn boundaries are not', () => {
  const messages = [human('做事'), assistant_('做过')];
  assert.equal(
    shouldCheckpoint({ reason: 'compaction', messages, lastCheckpointTurn: 0, turn: 1, config: checkpointConfig })
      .write,
    true,
  );
  assert.equal(
    shouldCheckpoint({ reason: 'turn', messages, lastCheckpointTurn: 0, turn: 1, config: checkpointConfig })
      .write,
    false,
  );
});

test('nothing is written before the user has spoken', () => {
  for (const reason of ['turn', 'threshold', 'compaction']) {
    const verdict = shouldCheckpoint({
      reason,
      messages: [assistant_('自言自语')],
      lastCheckpointTurn: null,
      turn: 1,
      config: checkpointConfig,
    });
    assert.equal(verdict.write, false, reason);
    assert.match(verdict.why, /no user turn/);
  }
});

test('the cooldown is counted in turns, not in wall-clock time', () => {
  const messages = [human('做事')];
  const periodic = { ...checkpointConfig, onTurn: true, minTurnGap: 2, turnEvery: 3 };

  // `lastCheckpointTurn` is the first turn allowed to write again: a write at turn 1 with a gap
  // of 2 has already recorded 3, so turn 2 is still cooling down and turn 3 is open.
  const cooling = shouldCheckpoint({ reason: 'turn', messages, lastCheckpointTurn: 3, turn: 2, config: periodic });
  assert.equal(cooling.write, false);
  assert.match(cooling.why, /cooldown/);

  // Open, but the period has not come round yet.
  const tooSoon = shouldCheckpoint({ reason: 'turn', messages, lastCheckpointTurn: 3, turn: 3, config: periodic });
  assert.equal(tooSoon.write, false);
  assert.match(tooSoon.why, /not due/);

  // Both satisfied: due.
  const due = shouldCheckpoint({ reason: 'turn', messages, lastCheckpointTurn: 1, turn: 4, config: periodic });
  assert.equal(due.write, true);
  assert.match(due.why, /every 3 turns/);
});

test('the first turn has no cooldown to respect', () => {
  const verdict = shouldCheckpoint({
    reason: 'turn',
    messages: [human('第一句')],
    lastCheckpointTurn: null,
    turn: 1,
    config: { ...checkpointConfig, onTurn: true },
  });
  assert.equal(verdict.write, true);
});

test('a threshold fires on conversation size, and a disabled hook never fires', () => {
  const big = [human('x'.repeat(150))];
  assert.equal(
    shouldCheckpoint({ reason: 'threshold', messages: big, lastCheckpointTurn: 0, turn: 2, config: checkpointConfig })
      .write,
    true,
  );
  assert.equal(
    shouldCheckpoint({
      reason: 'compaction',
      messages: big,
      lastCheckpointTurn: 0,
      turn: 2,
      config: { ...checkpointConfig, enabled: false },
    }).write,
    false,
  );
});

test('summarise counts what the user said, not how many messages exist', () => {
  const messages = [human('一'), injected('简报'), assistant_('答'), human('二')];
  const counted = summarise(messages);
  // Four conversation messages, two of which the user wrote. The gap is the point: a brief and
  // a confirmation are conversation *to the model* and never a turn *by the user*.
  assert.equal(counted.humans, 2);
  assert.equal(counted.conversation, 4);
});

test('a rendered checkpoint names its session, project and trigger', () => {
  const markdown = renderCheckpoint({
    project: '  Memory ',
    sessionId: 'sess-abcdef123',
    reason: 'compaction',
    note: '## 进展\n拆了迁移',
    tail: '**用户**：拆一下',
    at: '2026-12-09T10:00:00Z',
  });
  assert.match(markdown, /^<!-- ams-checkpoint project=memory session=sess-abcdef123 reason=compaction at=/);
  assert.ok(markdown.includes('拆了迁移'));
  assert.ok(markdown.includes('原文尾部'));
  assert.equal(
    checkpointSignature({ project: 'Memory', sessionId: 'sess-abcdef123', reason: 'compaction', humans: 3 }),
    '检查点 memory 会话sess-abc compaction 第3轮',
  );
});

// ------------------------------------------------------------------- brief

const recallWith = (over) => ({
  facts: ['f_1'],
  context: 'f_1 @ sessions/remember.md#s-t1-b0 [用户]',
  coverage_line: '',
  contradictions: [],
  ...over,
});

const nextStepWith = (over) => ({ blocked: [], ready: [], ...over });

test('an empty memory produces no brief at all', () => {
  // An empty frame on every startup teaches the model to skip the frame.
  assert.equal(
    renderBrief({
      project: 'global',
      recall: { facts: [], context: '', contradictions: [], coverage_line: '' },
      nextStep: { blocked: [], ready: [] },
      at: 'now',
    }),
    '',
  );
});

test('a brief carries recall, contradictions side by side, and the next step', () => {
  const brief = renderBrief({
    project: 'global',
    recall: recallWith({
      contradictions: [{ statement: '周四上线', other_statement: '周五上线' }],
    }),
    nextStep: nextStepWith({
      blocked: [{ statement: '等评审', fact_type: 'blocker' }],
      ready: [{ statement: '写迁移脚本', fact_type: 'plan' }],
    }),
    at: '2026-12-09T10:00:00Z',
  });
  assert.match(brief, /^<!-- ams-brief project=global/);
  assert.ok(brief.includes('相关记忆'));
  assert.ok(brief.includes('未裁决的矛盾'));
  assert.ok(brief.includes('「周四上线」 与 「周五上线」'));
  assert.ok(brief.includes('等评审（blocker）'));
  assert.ok(brief.includes('写迁移脚本（plan）'));
  // The price of a memory system is that it can be wrong; the brief says so once.
  assert.ok(brief.includes('以当前对话为准'));
});

test('a brief with only a coverage line still says something', () => {
  const brief = renderBrief({
    project: 'p',
    recall: { facts: [], context: '', contradictions: [], coverage_line: '3 facts withheld (restricted)' },
    nextStep: nextStepWith(),
    at: 'now',
  });
  assert.ok(brief.includes('3 facts withheld'));
});

// -------------------------------------------------------------- remember

test('the confirmation names the facts instead of claiming success vaguely', () => {
  const text = rememberConfirmation([
    { fact_id: 'f_1', statement: '部署窗口定在周四晚八点' },
    { fact_id: 'f_2', statement: '回滚脚本不覆盖迁移' },
  ]);
  assert.match(text, /已记入长期记忆（2 条）/);
  assert.ok(text.includes('部署窗口定在周四晚八点'));
  assert.equal(rememberConfirmation([]), '');
  assert.equal(rememberConfirmation(undefined), '');
});