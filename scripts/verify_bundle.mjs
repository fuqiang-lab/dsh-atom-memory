/**
 * Bundle activation check — the DSH Host's side of the contract, without the Host.
 *
 * `probe_ams_hooks.py` proves AMS's half end to end. This proves the other half: that the
 * installed plugin, loaded the way the Host loads it, can register both MCP servers through
 * `ctx.mcpManager` and that the servers answer the exact tools the hooks call. A plugin can pass
 * every unit test and still be dead on arrival because the Host spawns MCP children with a
 * *scrubbed* environment (`DSH_*` and anything credential-shaped removed), so the only honest
 * check is a child process started under those same conditions.
 *
 * Usage: node scripts/verify_bundle.mjs [--profile-desktop]
 */

import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile } from 'node:fs/promises';
import { homedir, tmpdir } from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { pathToFileURL } from 'node:url';

import { resolveConfig } from '../plugin/src/config.js';
import { READ_SERVER, WRITE_SERVER, serverEntries, toolName, unwrapToolValue } from '../plugin/src/transport.js';

const results = [];
const SIDE_LLM = 'http://192.168.0.86:8888/v1';
const SESSION_LLM = 'http://192.168.0.99:9999/v1';
function check(name, fn) {
  return Promise.resolve()
    .then(fn)
    .then(() => {
      results.push({ name, ok: true });
      console.log(`  [ok  ] ${name}`);
    })
    .catch((error) => {
      results.push({ name, ok: false, error });
      console.log(`  [FAIL] ${name}\n         ${error.message}`);
    });
}

/**
 * The environment the Host gives an MCP child: everything sensitive-shaped and every `DSH_*`
 * removed, then the entry's own `env` merged on top. Mirrors `buildChildEnv` in the harness.
 */
function scrubbedChildEnv(extra) {
  const out = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (/KEY|PASSWORD|SECRET|TOKEN/i.test(key)) continue;
    if (key.startsWith('DSH_')) continue;
    out[key] = value;
  }
  return { ...out, ...extra };
}

/** One `python -m ams.mcp_server` child, spoken to with newline-delimited JSON-RPC. */
class McpProcess {
  constructor(entry) {
    this.entry = entry;
    this.nextId = 1;
    this.pending = new Map();
    this.buffer = '';
  }

  async start() {
    this.child = spawn(this.entry.command, this.entry.args, {
      env: scrubbedChildEnv(this.entry.env),
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    });
    this.stderr = '';
    this.child.stderr.setEncoding('utf8');
    this.child.stderr.on('data', (chunk) => {
      this.stderr += chunk;
    });
    this.child.stdout.setEncoding('utf8');
    this.child.stdout.on('data', (chunk) => {
      this.buffer += chunk;
      let index;
      while ((index = this.buffer.indexOf('\n')) !== -1) {
        const line = this.buffer.slice(0, index).trim();
        this.buffer = this.buffer.slice(index + 1);
        if (!line) continue;
        let frame;
        try {
          frame = JSON.parse(line);
        } catch {
          continue;
        }
        const waiter = this.pending.get(frame.id);
        if (waiter) {
          this.pending.delete(frame.id);
          waiter(frame);
        }
      }
    });
    await this.request('initialize', {
      protocolVersion: '2025-06-18',
      capabilities: {},
      clientInfo: { name: 'verify_bundle', version: '0.1.0' },
    });
    this.notify('notifications/initialized', {});
    return this;
  }

  request(method, params) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`${method}: timed out${this.stderr ? `; stderr: ${this.stderr.slice(-300)}` : ''}`));
      }, 30_000);
      this.pending.set(id, (frame) => {
        clearTimeout(timer);
        if (frame.error) {
          const error = new Error(`${method}: ${frame.error.message}`);
          error.code = frame.error.code;
          reject(error);
        } else {
          resolve(frame.result);
        }
      });
      this.child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
    });
  }

  notify(method, params) {
    this.child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', method, params })}\n`);
  }

  async toolNames() {
    const listed = await this.request('tools/list', {});
    return (listed.tools ?? []).map((tool) => tool.name);
  }

  async callRaw(name, args) {
    const result = await this.request('tools/call', { name, arguments: args });
    return unwrapToolValue(result);
  }

  stop() {
    try {
      this.child.kill();
    } catch {
      // Already gone.
    }
  }
}

async function main() {
  const home = homedir();
  const profileDir = path.join(home, '.dsh', 'profiles', 'desktop');
  const pluginDir = path.join(profileDir, 'node_modules', 'dsh-atom-memory');

  console.log('bundle activation check');
  console.log(`  plugin:  ${pluginDir}`);

  // ---------------------------------------------------------------- the bundle's own shape
  const pkg = JSON.parse(await readFile(path.join(pluginDir, 'package.json'), 'utf8'));
  await check('the installed package is named dsh-atom-memory', () => {
    assert.equal(pkg.name, 'dsh-atom-memory');
  });
  await check('the package declares a bundle patch', () => {
    assert.equal(pkg.dsh?.bundle?.patch, './cordis.patch.yml');
  });
  await check('the bundle patch names the same entry the profile inserts', async () => {
    const patch = await readFile(path.join(pluginDir, 'cordis.patch.yml'), 'utf8');
    assert.match(patch, /id: atom-memory/);
    assert.match(patch, /name: dsh-atom-memory/);
  });

  const mod = await import(pathToFileURL(path.join(pluginDir, 'index.js')).href);
  await check('the entry exports name, inject and apply', () => {
    assert.equal(mod.name, 'dsh-atom-memory');
    assert.ok(Array.isArray(mod.inject));
    assert.equal(typeof mod.apply, 'function');
    // All six: `index.js` reads every one of them at load (the prompt sections, the settings
    // route, and the settings page's config writer). This list drifted once -- 0.2.0 declared
    // three and then failed to start on the undeclared `systemPrompt` read -- so it is pinned.
    assert.deepEqual(mod.inject, [
      'mcpManager',
      'tools',
      'agents',
      'systemPrompt',
      'webServer',
      'configEditor',
    ]);
  });

  // ----------------------------------------------------- config, as the patch layer would load
  // The session endpoint is a *different* host here, which is what the profile must be, because
  // AMS refuses a side LLM that shares the session's endpoint (G2) — checked at the end.
  // No `db`: the default is what the check is about, and it must land outside the profile.
  const config = resolveConfig(
    {
      enabled: true,
      server: { python: process.env.PYTHON || 'python', readWrite: true },
      ams: {
        llmEndpoint: SIDE_LLM,
        llmModel: 'deepseek-v4.1-flash',
        llmApiKey: 'unused-in-this-check',
        sessionLlmEndpoint: SESSION_LLM,
      },
      project: { id: 'global', scope: 'global' },
    },
    { home: profileDir, userHome: home },
  );
  console.log(`  db:      ${config.server.db}`);
  console.log(`  side LLM ${config.ams.llmEndpoint} ${config.ams.llmModel}`);

  await check('the database path resolves into the user home, not the profile', () => {
    // One memory for every profile: a database inside `~/.dsh/profiles/<name>` is invisible to
    // the other profiles, which is the whole failure this default exists to avoid.
    assert.ok(config.server.db.startsWith(home), config.server.db);
    assert.ok(!config.server.db.includes(`${path.sep}profiles${path.sep}`), config.server.db);
  });
  await check('the side LLM is configured, so derivation stays on', () => {
    assert.ok(config.ams.llmEndpoint && config.ams.llmModel);
    assert.equal(config.turns.enabled, true);
    assert.equal(config.turns.extract, true);
    assert.equal(config.remember.enabled, true);
  });

  // ---------------------------------------------------- both servers, under the Host's env
  //
  // The path check above read the *default*, which is the deployment's real memory. The servers
  // below must not write there: a verification run must never add a fact to the user's memory,
  // and AMS keeps a forgotten fact's tombstone forever, so a fixed project in the real database
  // also makes the second run fail a check that is supposed to prove writing works. One throwaway
  // database per run, seeded by the same config the profile resolves.
  const runDb = path.join(await mkdtemp(path.join(tmpdir(), 'ams-verify-')), 'verify.sqlite3');
  config.server.db = runDb;
  console.log(`  run db:  ${runDb}`);
  const entries = serverEntries(config);
  let reader;
  let writer;
  await check('the read-only server starts and answers initialize/tools/list', async () => {
    reader = await new McpProcess(entries.read).start();
    const tools = await reader.toolNames();
    assert.ok(tools.length > 0, 'the reader must serve a catalogue');
    assert.ok(tools.includes('memory_recall'), tools.join(','));
    assert.ok(tools.includes('memory_next_step'), tools.join(','));
  });

  await check('the writer serves exactly the hook writes and nothing else', async () => {
    writer = await new McpProcess(entries.write).start();
    const tools = (await writer.toolNames()).sort();
    assert.deepEqual(tools, ['hook_remember', 'hook_snapshot', 'hook_turn']);
  });

  await check('the writer refuses memory_forget, even over the wire', async () => {
    await assert.rejects(
      () => writer.request('tools/call', { name: 'memory_forget', arguments: { project: 'global' } }),
      /unknown tool|not found|-32601|-32602/i,
    );
  });

  // ----------------------------------------------------- the tools the hooks actually call
  //
  // A fresh fence per run: AMS keeps a erased fact's existence as a tombstone forever, so a fixed
  // project name would make the *second* run dedup into that tombstone and then fail a check that
  // is supposed to prove writing works. A per-run project also keeps the check out of any real
  // project the user has.
  const project = `verify-${Date.now().toString(36)}`;
  await check('hook_remember writes a fact through provenance', async () => {
    const stored = await writer.callRaw('hook_remember', {
      project,
      session_id: 'verify0001',
      instruction: '验证脚本：把迁移拆成两步',
      at: '2026-12-09T04:00:00Z',
    });
    assert.ok(stored && stored.stored && stored.stored.length > 0, JSON.stringify(stored));
    assert.ok(stored.stored[0].fact_id);
  });

  await check('hook_turn records a turn and derives facts from it', async () => {
    const turn = await writer.callRaw('hook_turn', {
      project,
      session_id: 'verify0001',
      turn: 1,
      messages: [
        { role: 'user', text: '把迁移脚本拆成两步，先加列再回填。' },
        { role: 'assistant', text: '拆好了，回填走后台任务。' },
      ],
      at: '2026-12-09T04:01:00Z',
    });
    assert.ok(turn && turn.appended === true, JSON.stringify(turn));
    assert.ok(turn.file_path && turn.file_path.startsWith('sessions/'), JSON.stringify(turn));
  });

  await check('the record a fact cites exists on disk beside the database', async () => {
    const recordPath = path.join(path.dirname(runDb), 'sessions', project, 'verify0001.md');
    const text = await readFile(recordPath, 'utf8');
    assert.ok(text.includes('把迁移脚本拆成两步，先加列再回填。'), text.slice(0, 200));
    // The tool output and reasoning are refused by shape, so nothing else can be in there.
    assert.ok(!text.includes('```'), 'a record is conversation, not process context');
  });

  await check('the startup brief answers for this project', async () => {
    const brief = await reader.callRaw('hook_brief', { project });
    assert.ok(brief && brief.project === project, JSON.stringify(brief));
    assert.ok(brief.counts && typeof brief.counts.recent === 'number', JSON.stringify(brief));
  });

  await check('memory_recall sees what the writer wrote', async () => {
    const recalled = await reader.callRaw('memory_recall', { project, query: '迁移', limit: 5 });
    assert.ok(recalled && recalled.facts.length > 0, JSON.stringify(recalled));
  });

  await check('memory_next_step answers', async () => {
    const next = await reader.callRaw('memory_next_step', { project });
    assert.ok(next && Array.isArray(next.ready) && Array.isArray(next.blocked), JSON.stringify(next));
  });

  // ------------------------------------------------------------ the isolation gate (G2)
  //
  // AMS reports a refused call in the tool's payload (`{error: ...}`), not as a JSON-RPC error,
  // and it refuses *at use time* rather than at startup — so the server starting is not the
  // check. The check is that the hook which spends the side-LLM call is turned down.
  await check('a side LLM sharing the session endpoint is refused when a hook uses it', async () => {
    const bad = serverEntries({
      ...config,
      ams: { ...config.ams, sessionLlmEndpoint: config.ams.llmEndpoint },
    });
    const colliding = await new McpProcess(bad.write).start();
    try {
      const name = toolName(WRITE_SERVER, 'hook_remember');
      const result = await colliding.request('tools/call', {
        name: 'hook_remember',
        arguments: { project, session_id: 'verify0002', instruction: '记住：不应写入' },
      });
      const body = unwrapToolValue(result) ?? {};
      const text = JSON.stringify(body);
      assert.equal(typeof body.error, 'string', text);
      assert.match(body.error, /must differ|isolation/i);
      assert.equal(body.stored, undefined, 'refused means nothing was written');
    } finally {
      colliding.stop();
    }
  });

  reader?.stop();
  writer?.stop();

  // ------------------------------------------------------------------------------ verdict
  const failed = results.filter((entry) => !entry.ok);
  console.log('');
  if (failed.length) {
    console.log(`${failed.length} of ${results.length} checks failed`);
    process.exitCode = 1;
  } else {
    console.log(`all ${results.length} checks passed`);
  }
}

main().catch((error) => {
  console.error('the check itself failed:', error);
  process.exitCode = 2;
});