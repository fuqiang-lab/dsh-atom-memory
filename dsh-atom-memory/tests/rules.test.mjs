import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';

import { loadRules, matchRules } from '../lib/rules.js';
import { parseYaml } from '../lib/yaml.js';

const packageDir = resolve(import.meta.dirname, '..');
const ruleSet = loadRules(resolve(packageDir, 'rules.yaml'));

test('loads the four design rule classes', () => {
  const ids = ruleSet.rules.map(rule => rule.id).sort();
  assert.deepEqual(ids, ['constraint', 'identity', 'preference', 'remember']);
});

test('preference rule captures the containing sentence', () => {
  const matches = matchRules('我对花生过敏，别推荐含花生的食物。', ruleSet);
  const preference = matches.find(match => match.ruleId === 'preference');
  assert.ok(preference, 'preference rule should match');
  assert.equal(preference.fact, '我对花生过敏，别推荐含花生的食物。');
});

test('identity rule captures explicit identity', () => {
  const matches = matchRules('我是后端工程师，平时写 Go。', ruleSet);
  const identity = matches.find(match => match.ruleId === 'identity');
  assert.ok(identity);
  assert.match(identity.fact, /后端工程师/);
});

test('constraint rule matches after a comma or at the start', () => {
  const afterComma = matchRules('这个方案可以，但是不要改动数据库结构。', ruleSet);
  assert.ok(afterComma.some(match => match.ruleId === 'constraint'));
  const atStart = matchRules('必须用中文回复我。', ruleSet);
  assert.ok(atStart.some(match => match.ruleId === 'constraint'));
});

test('remember rule matches explicit memory requests', () => {
  const matches = matchRules('请记住我的项目代号是 Apollo。', ruleSet);
  assert.ok(matches.some(match => match.ruleId === 'remember'));
});

test('ordinary conversation does not trigger rules', () => {
  assert.deepEqual(matchRules('今天天气不错，帮我看看这个文件。', ruleSet), []);
  assert.deepEqual(matchRules('你好，谢谢！', ruleSet), []);
});

test('questions are not written as facts', () => {
  const matches = matchRules('我是谁？', ruleSet);
  assert.equal(matches.length, 0);
});

test('duplicate sentences are written once per message', () => {
  const matches = matchRules('我叫张三。我叫张三。', ruleSet);
  assert.equal(matches.filter(match => match.ruleId === 'identity').length, 1);
});

test('disabled rule class is skipped', () => {
  const source = `
rules:
  - id: off
    patterns:
      - "hello"
    enabled: false
  - id: on
    patterns:
      - "world"
`;
  const parsed = parseYaml(source);
  assert.equal(parsed.rules.length, 2);
  assert.equal(parsed.rules[1].patterns[0], 'world');
});
