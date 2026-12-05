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
  list with edit/delete, the entity co-occurrence graph, and snapshot export/import.

## Requirements

- Python 3.11 or newer on the Host machine, with `jieba`, `sqlite-vec`, and
  `PyYAML`. The AMS library itself must be importable (`pip install -e` the AMS
  checkout, or set `ams_lib_path`).
- For production quality, an OpenAI-compatible embeddings endpoint and a
  side-LLM endpoint for extraction. Without them the plugin still runs with a
  deterministic local fallback: lexical hash embeddings and line-based fact
  extraction. Entity linking and lesson extraction are then unavailable, and the
  health endpoint reports the degradation.

## Usage

1. Install the bundle from this directory.
2. Start a new session. The first message triggers recall; ask something that
   refers to past context ("what do I usually prefer?") to confirm memories are
   injected.
3. Open Settings → Memory to add profile facts, review what was captured, or
   export a snapshot.

## Limitations

- The backend runs as a local Python sidecar; a missing Python installation means
  memory is silently unavailable for the session (the conversation still works).
- First-turn recall waits at most `search_timeout_seconds` (3 s by default), then
  continues without memories.
- The graph is an entity co-occurrence view, not a knowledge graph: it has no
  relationship predicates and no multi-hop queries.
- Snapshot import `replace` mode requires the confirm phrase and is re-validated by
  AMS; export files contain personal memories and are never uploaded anywhere.
