/**
 * Repository packaging checks.
 *
 * The installable package lives at the repository root, while the plugin keeps
 * its own directory. These tests keep the two manifests consistent: the root
 * manifest must be the bundle DSH installs, must expose the plugin entry points
 * and locales, and must ship the AMS sources the sidecar imports.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { parseYaml } from '../lib/yaml.js';
import { normalizeConfig } from '../lib/config.js';

const packageDir = dirname(dirname(fileURLToPath(import.meta.url)));
const repoRoot = dirname(packageDir);
const rootManifest = JSON.parse(readFileSync(resolve(repoRoot, 'package.json'), 'utf8'));
const pluginManifest = JSON.parse(readFileSync(resolve(packageDir, 'package.json'), 'utf8'));

function locale(language) {
  return JSON.parse(readFileSync(resolve(repoRoot, 'locale', `${language}.json`), 'utf8'));
}

test('root manifest is the bundle DSH installs', () => {
  assert.equal(rootManifest.name, pluginManifest.name);
  assert.equal(typeof rootManifest.dsh?.bundle?.patch, 'string');
  const patch = resolve(repoRoot, rootManifest.dsh.bundle.patch);
  assert.ok(existsSync(patch), `bundle patch is missing: ${rootManifest.dsh.bundle.patch}`);
  const layers = parseYaml(readFileSync(patch, 'utf8'));
  assert.ok(Array.isArray(layers) && layers.length > 0, 'bundle patch has no entries');
  const rows = layers.flatMap(layer => layer?.insert ?? []);
  assert.ok(rows.length > 0, 'bundle patch inserts no plugin rows');
  for (const row of rows) {
    assert.equal(row.name, rootManifest.name, 'a patch row names another module');
  }
});

test('root exports resolve inside the package', () => {
  const exports = rootManifest.exports ?? {};
  assert.equal(exports['.'], './dsh-atom-memory/index.js');
  assert.equal(exports['./client'], './dsh-atom-memory/client.js');
  assert.equal(exports['./icon'], './dsh-atom-memory/icon.svg');
  assert.equal(exports['./locale/*.json'], './locale/*.json');
  for (const target of [exports['.'], exports['./client'], exports['./icon']]) {
    assert.ok(existsSync(resolve(repoRoot, target)), `export target is missing: ${target}`);
  }
  assert.ok(existsSync(resolve(repoRoot, 'locale', 'en.json')));
  assert.ok(existsSync(resolve(repoRoot, 'locale', 'zh.json')));
});

test('the package ships the plugin and the AMS sources', () => {
  for (const entry of ['dsh-atom-memory', 'src', 'pyproject.toml']) {
    assert.ok(rootManifest.files.includes(entry), `files is missing ${entry}`);
  }
  assert.ok(existsSync(resolve(repoRoot, 'src', 'ams', '__init__.py')));
  for (const file of ['index.js', 'client.js', 'cordis.patch.yml', 'icon.svg', 'locale/en.json']) {
    assert.ok(existsSync(resolve(packageDir, file)), `plugin file is missing: ${file}`);
  }
});

test('root locales mirror the plugin locales and point at the detail document', () => {
  for (const language of ['en', 'zh']) {
    const root = locale(language).meta;
    const plugin = JSON.parse(readFileSync(resolve(packageDir, 'locale', `${language}.json`), 'utf8')).meta;
    assert.equal(root.title, plugin.title);
    assert.equal(root.description, plugin.description);
    // The root package resolves the detail document from the repository root;
    // the plugin directory keeps its own path for a directory install of it.
    assert.equal(root.detail, `dsh-atom-memory/${plugin.detail}`);
    assert.ok(existsSync(resolve(repoRoot, root.detail)), `detail document is missing: ${root.detail}`);
    assert.ok(existsSync(resolve(packageDir, plugin.detail)), `detail document is missing: ${plugin.detail}`);
  }
});

test('the sidecar finds bundled AMS sources without configuration', () => {
  const config = normalizeConfig({}, { packageDir });
  assert.equal(config.amsLibPath, resolve(repoRoot, 'src'));
});

test('an explicit library path still wins over the bundled sources', () => {
  const config = normalizeConfig({ ams_lib_path: './vendor' }, { packageDir });
  assert.equal(config.amsLibPath, resolve(packageDir, 'vendor'));
});
