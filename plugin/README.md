# dsh-atom-memory

The DeepSeek Harness half of the AMS memory system. It connects DSH to [AMS](../src/ams) over
MCP and decides **when** memory is read and written; AMS decides **what** a memory is, composes
it, and stores it.

Three triggers, one rule each:

| When | What happens |
| --- | --- |
| Session start | Recall active tasks and recent work, inject one brief |
| Compaction (and, opt-in, a settling turn) | Write a checkpoint note before the context is replaced |
| The user says 「记住…」 | Hand the instruction to AMS, which extracts and stores the facts |

## Why two servers on one database

Both hooks and the model need memory, but they must not have the same power over it — and they
must not share a vocabulary:

| Server | Catalogue | Who calls it |
| --- | --- | --- |
| `ams` | the whole read catalogue, plus `hook_extract`/`hook_summarise` | the plugin only |
| `ams_writer` | `hook_remember`, `hook_checkpoint` only | the plugin only |

### What the model actually sees

Neither server reaches the model. They are a harness-side interface: a way for hooks written in
JavaScript to reach a memory written in Python. Their tools speak an operator's language —
projects, fences, tombstones, edges, coverage — which makes the memory auditable and would make
a model reason about storage instead of about the user.

So the plugin masks every `mcp__ams__*` and `mcp__ams_writer__*` name with
`ctx.tools.restrict({ deny })` on each agent's own scope, and registers four ordinary DSH tools
in their place:

| Tool | Does |
| --- | --- |
| `memory_read` | Recall: the remembered text, with citations and any contradictions. |
| `memory_search` | Whether something is remembered at all; ids and scores, no contents. |
| `memory_add` | Ask memory to remember an instruction, exactly as the user put it. |
| `memory_lookup` | One fact's whole record, so the model can say why it believes something. |

Two consequences worth knowing before changing this:

- The mask is **deny-only and computed from the registry**, never hardcoded. `restrict()` throws
  on a name that does not exist, and a thrown mask hides nothing — so the names are read from
  what the MCP client registered. A build with fewer tools masks fewer tools.
- The mask is **on the agent, not on the root**, because `restrict()` also governs
  `ctx.tools.execute`, which is the path every hook write uses. A root-level mask would silence
  the plugin's own checkpoints along with the model's access.

The writer runs with `--allow-write --tools hook_remember,hook_checkpoint`, so `memory_forget`
is not merely unused where the hooks write — it is not reachable there at all.

## Configuration

`cordis.patch.yml` in this package is the bundle default; a profile's own `cordis.patch.yml`
overrides it. Every value below is optional except the side LLM.

| Key | Default | Notes |
| --- | --- | --- |
| `server.python` | `python` | Must import AMS. Editable installs put the `.pth` in a user site, so this has to be the right interpreter. |
| `server.db` | `<user home>/.dsh/memory/ams.sqlite3` | Shared by every profile on the machine. An explicit value wins; an absolute path is kept, a relative one resolves against the profile home. |
| `server.readWrite` | `true` | `false` disables the write server, the checkpoint hook and 记住. |
| `ams.pythonPath` | — | Passed as `PYTHONPATH`; needed when AMS is a `src/` checkout and not installed. |
| `ams.llmEndpoint`, `ams.llmModel` | — | The side LLM. **No default**, see G2 below. |
| `ams.llmApiKey` | — | The key, **or the name of a variable holding it**. |
| `ams.sessionLlmEndpoint` | — | Leave empty, see G2 below. |
| `project.id` / `project.scope` | `global` / `global` | The memory fence. `scope: directory` opts in to per-directory fences. |
| `brief.*` | `limit 8`, `tokens 1200` | The startup brief. |
| `checkpoint.onCompaction` | `true` | Forced: it is the write that survives compaction. |
| `checkpoint.onTurn` | `false` | Off because a checkpoint costs a model call and a turn must not wait for one. |
| `checkpoint.thresholdChars` | `6000` | A turn checkpoint becomes due once the conversation is this large. |
| `remember.confirm` | `true` | Confirm in-session with the facts AMS actually stored. |

### G2: the side LLM is not the session model

AMS will not fall back to the session model for memory work, and it refuses a side LLM whose
endpoint resolves to the same host as the declared session endpoint. So:

- set `ams.llmEndpoint` to the model AMS may use (**not** necessarily the session's);
- leave `ams.sessionLlmEndpoint` **empty** unless you know it differs — an empty value means
  "not declared", which is honest, and a wrong value refuses every write hook.

If `ams.llmEndpoint`/`ams.llmModel` are empty the plugin still starts; the write hooks are
switched off once, with a logged reason, instead of failing every turn.

### Why the API key is special

The Host spawns MCP children with a **scrubbed** environment: `DSH_*` and anything
key/password/secret/token-shaped is removed. So nothing is inherited — a variable set in your
shell may never reach the child. `ams.llmApiKey` accepts either a literal key or the *name* of a
variable, and resolves the name in the Host process before handing the value to the child.

## Installation

```powershell
# 1. Make the package resolvable in the profile
npm install dsh-atom-memory --prefix "$env:USERPROFILE\.dsh\profiles\<profile>"

# 2. Insert it, and disable any other memory bundle: two sets of hooks on the same events means
#    two briefs and two checkpoints per session.
```

```yaml
# cordis.patch.yml in the profile
- id: atom-memory
  name: dsh-atom-memory
  config:
    enabled: true
    server:
      # Shared by every profile. Do NOT use a relative path like `memory/memory.sqlite3`: it
      # resolves against this profile and gives each profile its own memory.
      db: .dsh/memory/ams.sqlite3
    ams:
      llmEndpoint: http://your-side-llm/v1
      llmModel: your-model
      llmApiKey: YOUR_KEY_VARIABLE_NAME
```

### Installing from a checkout

`npm install` above is the normal path. When working from this repository instead, point npm at the
package directory so the install keeps the same file set the registry ships:

```powershell
npm install "$env:USERPROFILE\path\to\dsh-atom-memory\plugin" --prefix "$env:USERPROFILE\.dsh\profiles\<profile>"
```

Copy the directory by hand only if npm is unavailable, and copy all of it — `locale/` included. The
plugin inlines its dictionaries for the Client, but the Host still reads `locale/*.json` for metadata;
a `plugin\locale` directory that is missing or empty surfaces as
`Plugin metadata for dsh-atom-memory: ENOENT ... scandir '...\plugin\locale'`. That path names the
copy the Host scanned, so a `node_modules` install and a hand-copied install fail in different places.

### One memory across profiles

A DSH profile is its own home (`~/.dsh/profiles/<name>`), so anything this plugin resolves
against the profile lands inside it. The memory is deliberately not one of those things: the
default database is `~/.dsh/memory/ams.sqlite3`, beside the `profiles` directory, so the desktop,
headless and web profiles all read and write the same facts. The user profile (`user.md`) follows
the database and is shared for the same reason.

Moving an existing install: stop DSH, move the old `profiles/<name>/memory/memory.sqlite3`
(plus its `-wal` and `-shm` siblings) to `~/.dsh/memory/ams.sqlite3`, then set `server.db` as
above. Nothing to carry over means nothing to move: point `server.db` at the path and AMS
creates the file on first use.

The profile patch **replaces** the whole `mcp-manager` `servers` map, so never put these servers
there — this plugin registers them itself as effects of its own fiber.

## Verifying

```powershell
node --test "test/*.test.mjs"          # the plugin, against a fake harness
node ../scripts/verify_bundle.mjs      # the installed bundle, against real MCP children
python ../scripts/probe_ams_hooks.py   # AMS's half, end to end, with a stub side LLM
```

`verify_bundle.mjs` is the one that matters before trusting a deployment: it starts both servers
under the same environment the Host would give them, checks the writer's narrowed catalogue, and
checks that a side LLM colliding with the session endpoint is refused rather than used. It runs
against a throwaway database: a verification run must never add a fact to the memory it is
checking.

### An empty database, with nothing in the log to explain it

Every write path can fail while the plugin still looks healthy — hooks record the failure and
carry on, the model tools answer with the same one-line message, and the database stays empty.
Two causes have shipped, and both messages blame the transport for a call that never happened:

> `Tool batch execution failed`

That is `ToolBatchExecutionError`, the harness's wrapper around whatever threw inside
`tools.execute()`. When it appears for `memory_read`/`memory_search`/`memory_add`, the cause is
almost always the bridge, not AMS: `ToolExecutionInput.signal` is **required**, the batch
scheduler reads `signal.aborted` before dispatching, and an omitted signal is a `TypeError` — not
a "memory is not configured" error. `src/transport.js` therefore always supplies one: the step's
own signal for model tools, `AbortSignal.timeout(budget)` for hooks, combined with `AbortSignal.any`
so neither a hung sidecar nor a cancelled turn leaves a call running.

> `mcp__ams_writer__hook_remember: the tool dispatcher returned no result`

That one is the *answer*, read as the wrong shape. A batch settles as DSH's `ToolBatchResult`,
`{ results: [{ callId, result }], additionalContexts, concluded }`: entries are keyed by `callId`,
never by tool name, and the outcome is nested under `result`. A reader that looks for a `calls`
array finds nothing on every call — including the ones that succeeded — and reports the line
above. `findCallEntry` in `src/transport.js` reads the real shape and correlates on the id the
bridge itself put on the call block.

`test/bridge.test.mjs` pins both contracts, and its fakes are copies of `ToolBatchInput` and
`ToolBatchResult` from `@deepseek-ai/dsh-tools` rather than guesses.

If the database is still empty after that, check the two things this plugin disables on purpose:

```powershell
python -m ams.cli --db "$env:USERPROFILE\.dsh\memory\ams.sqlite3" status   # AMS's own view
```

and `ams.llmEndpoint`/`ams.llmModel`: without a side LLM the plugin starts with 记住 and
checkpoints turned off, and says so at load.

## What is verified, and what is not

Verified: the hooks against a fake harness; the bridge against DSH's dispatch contract (a signal,
a model-shaped call block, a `results`/`callId` answer, a deadline, cancellation, error payloads,
the MCP wrapper unwrapped once); both MCP servers over stdio with AMS's real behaviour; the
capability split; the isolation refusal; the bundle's module shape and patch.

Not verified, because it needs a running Host: that `agent/turn-stopping` delivers an `agent` in
its payload (the hook falls back to `ctx.agents.currentInitiator?.()` when it does not), and that
the Host resolves `dsh-atom-memory` from the profile's `node_modules`. A restart of DSH is what
exercises both.