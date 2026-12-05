# Atom Memory

Long-term memory for DeepSeek Harness, backed by the Agent Memory System (AMS).

## What it does

- **Automatic recall.** On the first user message the plugin searches AMS with that
  message and adds the matching memories to the system prompt, so the model starts
  the conversation already knowing the user's preferences and constraints.
- **Rule-based capture.** A configurable `rules.yaml` recognizes explicit
  preferences, identity statements, strong constraints, and messages that ask the
  agent to remember something. A match is written to AMS without waiting for the
  model to decide.
- **Explicit tools.** `memory_add`, `memory_search`, and `memory_forget` let the
  model write, look up, and delete memories. Every write is asynchronous: the tool
  returns `accepted`, and the memory becomes searchable a few seconds later.
- **Session-end fallback.** Buffered user messages are flushed to AMS when the
  session ends or the 10-turn / 20-message / 5-minute thresholds are reached, so a
  missed model decision does not lose the memory.
- **Memory settings page.** Settings → Memory shows the user profile, the memory
  list, the entity co-occurrence graph, and snapshot export/import. Every listed
  memory — including each profile entry — can be edited in place or deleted.

## Requirements

- Python 3.11 or newer on the Host machine, with `jieba`, `sqlite-vec`, and
  `PyYAML`. Installing this package brings the AMS sources with it (`src/` beside
  the plugin directory), so no separate `pip install -e` is needed; a directory
  install of only the plugin folder still requires an importable AMS library or
  `ams_lib_path`.
- For production quality, an OpenAI-compatible embeddings endpoint and a
  side-LLM endpoint for extraction. Without them the plugin still runs with a
  deterministic local fallback: lexical hash embeddings and line-based fact
  extraction. Entity linking and lesson extraction are then unavailable, and the
  health endpoint reports the degradation.

## Usage

1. Install the bundle: add the repository root as a GitHub repository or as a
   local directory, so the plugin and the AMS sources arrive together.
2. Start a new session. The first message triggers recall; ask something that
   refers to past context ("what do I usually prefer?") to confirm memories are
   injected.
3. Open Settings → Memory to add profile facts, review what was captured, or
   export a snapshot.

## Limitations

- The backend runs as a local Python sidecar. A missing Python installation or
  a missing `jieba` / `sqlite-vec` / `PyYAML` package keeps memory off for the
  session; the plugin checks at startup and shows the missing package names plus
  a ready-to-run `pip install` command above the composer and in Settings →
  Memory, while the conversation keeps working.
- First-turn recall waits at most `search_timeout_seconds` (3 s by default), then
  continues without memories.
- The graph is an entity co-occurrence view, not a knowledge graph: it has no
  relationship predicates and no multi-hop queries.
- Snapshot import `replace` mode requires the confirm phrase and is re-validated by
  AMS; export files contain personal memories and are never uploaded anywhere.
