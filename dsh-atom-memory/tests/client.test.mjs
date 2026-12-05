/**
 * Client bundle smoke checks.
 *
 * `client.js` is a browser module that the Web GUI loads through
 * `window.__ModuleLoader__`. This test evaluates it with a stub loader and
 * React so the factory's registration surface and both locale dictionaries are
 * checked without a browser.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const packageDir = resolve(import.meta.dirname, '..');

function stubReact() {
  return {
    createElement: (type, props, ...children) => ({ type, props, children }),
    useCallback: value => value,
    useMemo: factory => factory(),
    useRef: value => ({ current: value }),
    useState: initial => [typeof initial === 'function' ? initial() : initial, () => {}],
    useEffect: () => {},
    useSyncExternalStore: () => undefined,
    createContext: () => ({ Provider: null, Consumer: null }),
    Fragment: 'fragment',
  };
}

async function loadClient() {
  let definition = null;
  globalThis.window = {
    __ModuleLoader__: {
      load(next) {
        definition = next;
      },
    },
  };
  await import('../client.js');
  delete globalThis.window;
  assert.ok(definition, 'client.js did not call window.__ModuleLoader__.load');
  return definition;
}

test('client registers its settings section, composer notice and locales', async () => {
  const definition = await loadClient();
  assert.equal(definition.id, 'dsh-atom-memory');

  const dictionaries = {};
  const slots = [];
  const effects = [];
  const ctx = {
    locale: {
      bind: () => key => key,
      register: (namespace, language, dictionary) => {
        assert.equal(namespace, 'atomMemory');
        dictionaries[language] = dictionary;
        return () => {};
      },
    },
    slots: {
      inject: (name, callback) => callback(),
      register: registration => {
        slots.push(registration.name);
        return () => {};
      },
    },
    effect: (callback, label) => {
      effects.push(label);
      return callback();
    },
  };

  const bundle = definition.factory(() => stubReact());
  assert.deepEqual(bundle.inject, ['slots', 'locale']);
  bundle.apply(ctx);

  assert.deepEqual(Object.keys(dictionaries).sort(), ['en', 'zh']);
  assert.deepEqual([...new Set(slots)].sort(), ['conversation.input.dock', 'settings.section']);

  const english = Object.keys(dictionaries.en).sort();
  const chinese = Object.keys(dictionaries.zh).sort();
  assert.deepEqual(english, chinese, 'locale dictionaries disagree on their keys');
  for (const key of [
    'backendMissingDeps',
    'dismiss',
    'backendUnavailable',
    'tabMemories',
    'edit',
    'delete',
    'profileRowActions',
    'profileEditAria',
    'profileDeleteConfirm',
    'profileUpdated',
    'profileDeleted',
    'tabBackend',
    'backendSave',
    'backendEndpointLabel',
    'backendDimensionLabel',
  ]) {
    assert.ok(english.includes(key), `locale dictionaries are missing ${key}`);
  }
  // Every literal key the page asks for must exist in both dictionaries: a
  // typo would otherwise render the raw key at runtime only.
  const source = readFileSync(resolve(packageDir, 'client.js'), 'utf8');
  const used = new Set([...source.matchAll(/\bt\('([A-Za-z0-9_]+)'/g)].map(match => match[1]));
  const missing = [...used].filter(key => !english.includes(key)).sort();
  assert.deepEqual(missing, [], `client.js uses undeclared translation keys: ${missing.join(', ')}`);
  for (const language of ['en', 'zh']) {
    assert.match(dictionaries[language].backendMissingDeps, /\{packages\}/);
    assert.match(dictionaries[language].backendMissingDeps, /\{command\}/);
  }
});

test('client locale files keep the metadata the package manager reads', () => {
  for (const language of ['en', 'zh']) {
    const locale = JSON.parse(readFileSync(resolve(packageDir, 'locale', `${language}.json`), 'utf8'));
    assert.equal(typeof locale.meta.title, 'string');
    assert.ok(locale.meta.title.length > 0);
    assert.equal(typeof locale.meta.description, 'string');
    assert.ok(locale.meta.description.length > 0);
  }
});
