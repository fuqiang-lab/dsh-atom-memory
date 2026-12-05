/**
 * Deterministic capture rules (design §5.1).
 *
 * Rules are data, not code: `rules.yaml` is parsed with the bundled YAML
 * reader and every pattern is compiled once. A hit writes the *sentence that
 * contains the match* as one atomic fact — the pattern only has to find the
 * trigger, never the whole statement.
 */

import { readFileSync } from 'node:fs';
import { extname } from 'node:path';

import { parseYaml } from './yaml.js';

const BOUNDARY = /[。！？!?\n]/;

function sentenceAt(text, index) {
  let start = 0;
  for (let cursor = index; cursor >= 0; cursor -= 1) {
    if (BOUNDARY.test(text[cursor])) {
      start = cursor + 1;
      break;
    }
  }
  let end = text.length;
  for (let cursor = index; cursor < text.length; cursor += 1) {
    if (BOUNDARY.test(text[cursor])) {
      end = cursor + 1;
      break;
    }
  }
  return text.slice(start, end);
}

function normalizeSpace(text) {
  return text.replace(/[ \t\u3000]+/g, ' ').replace(/\s+/g, ' ').trim();
}

function stripDecorations(sentence) {
  return sentence
    .replace(/^[\s"“”'‘’「」『』()（）[\]【】]+/, '')
    .replace(/[\s"“”'‘’「」『』()（）[\]【】]+$/, '')
    .trim();
}

function compileRule(raw, index) {
  const id = String(raw?.id ?? `rule_${index}`);
  const patterns = Array.isArray(raw?.patterns) ? raw.patterns : [];
  if (patterns.length === 0) {
    throw new Error(`dsh-atom-memory: rules.${id} has no patterns`);
  }
  const compiled = patterns.map(pattern => {
    try {
      return new RegExp(String(pattern), 'i');
    } catch (error) {
      throw new Error(`dsh-atom-memory: rules.${id} has an invalid pattern ${JSON.stringify(pattern)}: ${error.message}`);
    }
  });
  const minChars = Number.isFinite(Number(raw?.min_chars)) ? Number(raw.min_chars) : 4;
  const maxChars = Number.isFinite(Number(raw?.max_chars)) ? Number(raw.max_chars) : 200;
  return {
    id,
    label: String(raw?.label ?? id),
    description: String(raw?.description ?? ''),
    enabled: raw?.enabled !== false,
    patterns: compiled,
    minChars,
    maxChars,
  };
}

/**
 * @param {string} path
 * @returns {{ rules: object[], path: string }}
 */
export function loadRules(path) {
  const text = readFileSync(path, 'utf8');
  let document;
  if (extname(path).toLowerCase() === '.json' || text.trimStart().startsWith('{')) {
    document = JSON.parse(text);
  } else {
    document = parseYaml(text);
  }
  const rawRules = Array.isArray(document) ? document : document?.rules;
  if (!Array.isArray(rawRules)) {
    throw new Error(`dsh-atom-memory: ${path} must contain a "rules" sequence`);
  }
  const rules = rawRules.map(compileRule);
  return { rules, path };
}

/**
 * Match one user message.
 * @param {string} text
 * @param {{ rules: object[] }} ruleSet
 * @returns {{ ruleId: string, label: string, fact: string }[]}
 */
export function matchRules(text, ruleSet) {
  const source = String(text ?? '');
  if (!source.trim() || !ruleSet?.rules?.length) return [];
  const matches = [];
  const seen = new Set();
  for (const rule of ruleSet.rules) {
    if (!rule.enabled) continue;
    for (const pattern of rule.patterns) {
      pattern.lastIndex = 0;
      if (!pattern.test(source)) continue;
      const executed = pattern.exec(source);
      if (!executed) continue;
      const sentence = stripDecorations(normalizeSpace(sentenceAt(source, executed.index)));
      if (!sentence) continue;
      if (sentence.length < rule.minChars || sentence.length > rule.maxChars) continue;
      if (/[?？]\s*$/.test(sentence.replace(/[。！!]\s*$/, ''))) continue;
      const key = sentence.toLocaleLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      matches.push({ ruleId: rule.id, label: rule.label, fact: sentence });
    }
  }
  return matches;
}
