/**
 * The model-facing memory contract, checked against the *installed* `defineTool`.
 *
 * `defineTool` lives in the running installation (`app.asar/dsh/node_modules/@deepseek-ai/dsh-tools`)
 * and is resolved at plugin load. Two of its fields are read before a tool exists at all --
 * `output.render` unconditionally, `parameters` compiled as a property map -- so a definition
 * that drifts from that shape does not fail a tool call: it fails the host's load, and DSH does
 * not start. That is exactly how 0.2.0 broke, and the unit tests could not see it because they
 * stub `defineTool` with something looser than the real thing.
 *
 * So this probe takes the real one: it extracts the installed package out of `app.asar`, stubs
 * its electron-side dependencies, and builds the plugin's four definitions with it. It fails
 * loudly, with the harness's own error, if a definition would not survive load.
 *
 * Usage: node tools/tool-contract-probe.mjs [path-to-app.asar]
 */

import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, rmSync, writeFileSync, mkdirSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { buildMemoryTools } from '../plugin/src/memory-tools.js';

const here = dirname(fileURLToPath(import.meta.url));

/** Where a Windows desktop install keeps the archive. Override with an argument or env var. */
const candidateArchives = [
  process.argv[2],
  process.env.DSH_APP_ASAR,
  join(process.env.LOCALAPPDATA ?? '', 'Programs', 'DeepSeek Harness', 'resources', 'app.asar'),
].filter((value) => typeof value === 'string' && value.length > 0);

const archive = candidateArchives.find((value) => existsSync(value));
if (!archive) {
  console.error('no app.asar found; pass one as an argument or set DSH_APP_ASAR');
  process.exit(2);
}

const LIB_FILES = ['lib/index.js', 'lib/pipeline.js'];
const PACKAGE_FILES = ['package.json'];

const work = mkdtempSync(join(tmpdir(), 'dsh-tool-contract-'));
const toolsPkg = join(work, 'node_modules', '@deepseek-ai', 'dsh-tools');

try {
  mkdirSync(join(toolsPkg, 'lib'), { recursive: true });
  const extract = (member, destination) =>
    execFileSync(process.execPath, [join(here, 'asar-extract.mjs'), archive, member, destination], { stdio: 'pipe' });

  for (const file of PACKAGE_FILES) extract(`dsh/node_modules/@deepseek-ai/dsh-tools/${file}`, join(toolsPkg, file));
  for (const file of LIB_FILES) extract(`dsh/node_modules/@deepseek-ai/dsh-tools/${file}`, join(toolsPkg, file));

  // A `shared-<hash>.js` chunk carries the schema compiler; its name is content-hashed, so it
  // has to be read out of the archive's directory listing rather than guessed.
  const libPath = join(toolsPkg, 'lib');
  const listing = execFileSync(
    process.execPath,
    [join(here, 'asar-extract.mjs'), archive, 'dsh/node_modules/@deepseek-ai/dsh-tools/lib'],
    { encoding: 'utf8' },
  );
  for (const line of listing.split('\n')) {
    const name = line.trim().split(/\s+/)[1];
    if (!name || !name.startsWith('shared-') || !name.endsWith('.js')) continue;
    extract(`dsh/node_modules/@deepseek-ai/dsh-tools/lib/${name}`, join(libPath, name));
  }

  execFileSync(process.execPath, [join(here, 'asar-dep-stubs.mjs'), libPath], { stdio: 'pipe' });

  const entry = join(libPath, 'index.js');
  const { defineTool } = await import(pathToFileURL(entry).href);

  const definitions = buildMemoryTools({
    defineTool,
    bridge: { call: async () => ({}) },
    projectFor: () => 'global',
    sessionFor: () => ({ sessionId: 's1' }),
  });

  let failures = 0;
  for (const tool of definitions) {
    const rendered = tool.output.render({}, {});
    if (!Array.isArray(rendered) || rendered.length === 0) {
      console.error(`FAIL ${tool.name}: output.render returned no content blocks`);
      failures++;
      continue;
    }
    console.log(`ok   ${tool.name}: accepted by the installed defineTool, render() -> ${rendered.length} block(s)`);
  }

  const version = JSON.parse(readFileSync(join(toolsPkg, 'package.json'), 'utf8')).version;
  if (failures > 0) {
    console.error(`\n${failures} of ${definitions.length} definitions would fail the host's load (dsh-tools ${version})`);
    process.exit(1);
  }
  console.log(`\nall ${definitions.length} definitions accepted by dsh-tools ${version}`);
} finally {
  rmSync(work, { recursive: true, force: true });
}
