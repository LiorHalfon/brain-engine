# brain-engine

A memory server for AI agents. A vault is a folder of Markdown memories with YAML frontmatter. brain-engine indexes it with SQLite FTS5, builds a temporal knowledge graph of it with [Graphiti](https://github.com/getzep/graphiti), and serves both to agents over MCP.

```text
                 Markdown files, committed to git
                       SOURCE OF TRUTH
                             │
              ┌──────────────┴──────────────┐
              │                             │
            FTS5                        Graphiti
     document retrieval        entities, facts and time
              │                             │
              └──────────────┬──────────────┘
                             │
             one long-lived local MCP service
           (Streamable HTTP, 127.0.0.1:<port>/mcp)
                             │
       ┌─────────────┬───────┴──────┬──────────────┐
  Claude Code      Cursor       Gemini CLI    ChatGPT (later)
```

Every client connects to the same running service. It is the only process that opens Graphiti's embedded FalkorDB Lite database. Graphiti and SQLite are indexes you can throw away and rebuild. The Markdown is what counts.

It runs on macOS and Linux with Python 3.12 or later.

A vault holds no server code. It has a `brain.toml`, its `memory/` folder, a `pyproject.toml` that pins an engine tag, and whatever scripts it wants. A fix lands here once and reaches a vault when that vault bumps its pin.

## Vault layout

```text
my-vault/
├── brain.toml              # name, instructions, port, kinds; see below
├── pyproject.toml          # pins brain-engine
├── memory/                 # the Markdown, committed to git
│   ├── notes/
│   ├── sessions/
│   │   └── transcripts/
│   └── <one folder per kind you add>
└── .brain/                 # derived, per machine, ignored by git
    ├── index.sqlite3       # FTS5, plus one row per file (path, stat, id, status, hash)
    ├── graphiti.db         # embedded FalkorDB Lite
    ├── graph-state.sqlite3 # memory id <-> Graphiti episode, with content hashes
    ├── metrics.sqlite3     # how long each operation took on this machine
    └── service.lock        # held by the one process that owns the graph
```

Add the state folder to the vault's `.gitignore`. `examples/vault/` has a starting point.

## brain.toml

```toml
name = "my-memory"
instructions = """
My long-term memory, shared by every agent I work with. Call search_memory first. ...
"""
port = 8766
state_dir = ".brain"
dated_kinds = ["decision", "session", "transcript"]

[kinds]
decision = "decisions"
person = "people"
project = "projects"
```

| Field | Default | Meaning |
| --- | --- | --- |
| `name` | required | The MCP server name agents see. Also used in the state-lock message, CLI messages, each graph episode's source (`<name>:<path>`) and the default actor (`<name>/local`). |
| `instructions` | required | The text the MCP server sends agents when they connect. The engine ships none. |
| `port` | `8766` | Service port. |
| `memory_dir` | `memory` | The Markdown folder, relative to the vault. |
| `state_dir` | `.brain` | Index, graph, lock and metrics, relative to the vault. |
| `kinds` | see below | Memory kind to folder under `memory_dir`. `remember` refuses kinds not listed. |
| `dated_kinds` | `[]` | Kinds whose new filenames start with the date, for memories that record an event. |
| `graph_model`, `graph_small_model` | `gpt-6-luna` | The models Graphiti uses to extract entities and facts. |
| `graph_base_url` | OpenAI | An OpenAI-compatible server for `graph_model`, such as Ollama's `http://127.0.0.1:11434/v1`. It needs `graph_model` set, and that model then does all the work: `graph_small_model` is not used. See [A local language model](#a-local-language-model). |
| `graph_api_key_env` | unset | The environment variable with that server's API key. Unset, it gets no key. |
| `embedding_model` | `text-embedding-3-small` | The model that embeds entity names, facts and search queries. See [A local embedding model](#a-local-embedding-model). |
| `embedding_base_url` | OpenAI | An OpenAI-compatible server for the embedding model, such as Ollama's `http://127.0.0.1:11434/v1`. |
| `embedding_dimensions` | `1024` | How many dimensions of each vector to keep. |
| `embedding_query_instruction` | `""` | Text put in front of each search query, and not in front of names and facts, for models that expect one. |
| `embedding_api_key_env` | unset | The environment variable with the embedding server's API key. Unset, OpenAI's model takes `OPENAI_API_KEY` and another server gets no key. |

`remember` defaults to kind `note`, and `remember_session` writes `session` and `transcript`. If `kinds` leaves one of those out, the engine adds it: `note` to `notes/`, `session` to `sessions/`, `transcript` to `sessions/transcripts/`. Map them yourself to use other folders. A misspelled field, a dated kind with no folder or a missing `name` stops the engine with an error naming it.

The graph models are set explicitly so that a graphiti-core upgrade can't switch them without anyone noticing. graphiti-core 0.30.2 defaulted to `gpt-4.1-nano`, and once OpenAI retired it every ingest failed with `model_not_found`. If you pick another model, check that the pinned graphiti-core sends it valid parameters. Some versions sent `reasoning.effort: minimal` to models that reject it.

### A local embedding model

Every search embeds its query before Graphiti's hybrid search can run. With OpenAI's model that is a network call of about 210 ms on an open connection and about a second on a new one. A small model on the same machine takes about 30 ms. On two vaults' graphs, a search through the engine took 266 and 255 ms at the median with OpenAI's model, and 32 and 65 ms with the local one. Ingest also needs an LLM, which extracts entities and facts and can be [local too](#a-local-language-model).

[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) through [Ollama](https://ollama.com) is the tested choice:

```bash
brew install ollama
brew services start ollama          # starts at login
ollama pull qwen3-embedding:0.6b    # 639 MB
```

```toml
embedding_model = "qwen3-embedding:0.6b"
embedding_base_url = "http://127.0.0.1:11434/v1"
embedding_dimensions = 1024
embedding_query_instruction = "Instruct: Given a search query, retrieve facts from a memory store that answer it\nQuery: "
```

- It finds what OpenAI's model finds. Taking each memory's title as a query and the facts extracted from that memory as its answers, the engine's search had one in its top ten for 66% of 300 queries on a graph of 6,700 facts, against 65% with OpenAI's model. On a graph of 150 facts it was 95% against 89%. On memories not written in English, the two models were within noise of each other.
- Qwen3-Embedding needs the instruction. Compared on vectors alone, it had the right fact in its top five for 55% of queries without it and 63% with it, against 62% for OpenAI's model.
- Ollama unloads a model after 5 idle minutes. Loading it again adds about 0.8 s to the next search, which still fits the search budget. Start Ollama with `OLLAMA_KEEP_ALIVE=-1` to keep it loaded.
- If Ollama isn't running, search falls back to the graph's keyword index, and writes stay in Markdown and FTS until the graph can ingest them again, as with an OpenAI outage.

Vectors from different models don't compare, so graph-state records in `graph_meta` which model made the graph's vectors. When the graph opens with another model in `brain.toml`, the service logs it and re-embeds every entity name, fact and community name in the background. That makes no LLM calls and ingests nothing again. For 2,900 entities and 6,700 facts it took about four minutes. Until it's done, search takes its graph facts from the keyword index and writes to the graph wait. If a stop cuts a re-embed short, the next start does it again in full. One that fails, say because the embedding server isn't up yet, tries again every minute. A graph from before 0.1.6 counts as `text-embedding-3-small` at 1024 dimensions, the only model older engines used. Going back to OpenAI's model re-embeds the same way, with OpenAI calls.

### A local language model

Graphiti calls an LLM when it writes to the graph: to extract entities and facts from a memory, match them with those the graph has, and rewrite entity summaries. Search never calls it. The LLM can run on any server with OpenAI's `/chat/completions` API and JSON schema output, such as Ollama:

```toml
graph_model = "<model>"
graph_base_url = "http://127.0.0.1:11434/v1"
```

With a local embedding model as well, the engine makes no OpenAI calls and doesn't need `OPENAI_API_KEY`.

- No local LLM has been tested with the engine yet. [Graphiti warns](https://help.getzep.com/graphiti/configuration/llm-configuration) that smaller models may fail to extract data or to return the JSON it asks for. Try the model on a copy of the vault first.
- Graphiti's prompts carry the whole memory and parts of the graph. Ollama [defaults to a 4k context](https://docs.ollama.com/context-length) on machines with less than 24 GiB of VRAM. Start it with a larger `OLLAMA_CONTEXT_LENGTH`.
- Changing the LLM re-embeds and ingests nothing. Memories already in the graph keep the facts the old model extracted.
- If the server isn't running, writes stay in Markdown and FTS until the graph can ingest them again, as with an OpenAI outage.

## Environment variables

The environment overrides `brain.toml`, which overrides the engine defaults. A blank value counts as unset. The engine reads only the process environment and never loads `.env` itself. Let your task runner do that, with `set dotenv-load` in a `justfile` for example.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MEMORY_VAULT` | current directory | The vault folder, when `--vault` isn't given. |
| `MEMORY_ROOT` | `<vault>/<memory_dir>` | The Markdown folder. It moves only the Markdown; the state stays in the vault. |
| `MEMORY_HOST` | `127.0.0.1` | Bind address. Keep it on localhost, since the service has no authentication. |
| `MEMORY_PORT` | `port` | Service port. |
| `MEMORY_ACCESS` | `read-write` | `read-only` serves only `search_memory` and `get_memory`. |
| `MEMORY_ACTOR` | `<name>/local` | Written to each new memory's `generated.by`. |
| `MEMORY_HUMAN_ID` | `owner` | Written to `verified.by` as `human:<id>` when a memory is verified. |
| `MEMORY_GRAPH_ENABLED` | `true` | `false` serves Markdown and FTS only. |
| `MEMORY_GRAPH_MODEL`, `MEMORY_GRAPH_SMALL_MODEL` | `graph_model`, `graph_small_model` | Graphiti's models. |
| `OPENAI_API_KEY` | unset | Graphiti's LLM calls unless `graph_base_url` names another server, and its embedding calls unless `embedding_base_url` does. When either still uses OpenAI and the key is missing, the service logs a warning and serves Markdown and FTS. |

Access mode and actor belong to the service, so every connected client shares them.

## Installing in a vault

brain-engine isn't on PyPI. A vault installs a tag straight from GitHub with [uv](https://docs.astral.sh/uv/):

```toml
[project]
name = "my-vault"
version = "0"
requires-python = ">=3.12"
dependencies = ["brain-engine[graph] @ git+https://github.com/LiorHalfon/brain-engine@v0.1.2"]

[tool.uv]
package = false
```

```bash
uv sync
uv run brain-engine serve
```

The `graph` extra brings Graphiti and FalkorDB Lite. Without it the service runs on Markdown and FTS alone.

To upgrade, change the tag, run `uv lock`, and commit both files. Tags follow `vX.Y.Z`, and `CHANGELOG.md` says what each one changed.

### Running a vault against a local checkout

To try an engine change in a real vault before tagging it, layer your checkout over the vault's environment for one command:

```bash
uv run --project ~/my-vault --with-editable ~/git/brain-engine brain-engine serve --vault ~/my-vault
```

The vault's `pyproject.toml` and `uv.lock` don't change, so there is nothing to undo.

## Running the service

```bash
brain-engine serve          # Streamable HTTP on http://127.0.0.1:<port>/mcp
brain-engine search "query" # through the service if it runs, otherwise locally
brain-engine sync-graph     # ingest new and edited Markdown into Graphiti, remove deleted memories
brain-engine reindex        # rebuild the FTS5 index from the Markdown
brain-engine metrics        # how long operations took on this machine; --days N
```

Each command takes `--vault DIR`, then falls back to `MEMORY_VAULT`, then the current directory.

### One process owns the graph

The service opens the Markdown store, the FTS5 index and FalkorDB Lite once at start-up and shares them across all clients. It holds `service.lock` in the state folder while it runs, so:

- a second `serve` on the same vault refuses to start;
- `search` and `sync-graph` find the running service through the lock and call it over MCP. With no service running, they work locally and hold the lock while they do;
- `reindex` touches only SQLite and is safe at any time.

### Writes don't wait for the graph

A Graphiti ingest takes about 20 seconds of OpenAI calls, against about 40 ms for the Markdown write and FTS. While the service runs, `remember`, `remember_session`, `edit_memory` and `correct_memory` return once the Markdown file and FTS have the memory, with `"graph": {"queued": true, "memory_id": ...}`. One background worker ingests queued memories in write order, one at a time, because Graphiti resolves each episode's entities against the graph built so far. A memory edited again before its turn is ingested once, with its newest text.

- For about 20 seconds after a write, search finds the memory through FTS but not yet through graph facts.
- At start-up the service queues every memory `sync_memory_graph` would ingest. It compares the index's content hashes with graph-state's, so it queues only the memories the graph lacks, without reading the vault's files. It picks up memories pulled from git and anything still queued at the last stop.
- Stopping the service doesn't wait for an ingest in flight. The memory is already in Markdown and FTS, and the next start queues it again.
- A failed ingest is logged and recorded in graph-state and `metrics`, and the queue moves on. The next start retries it.
- If Graphiti didn't start, writes ingest right away and return the error, rather than queueing work that would fail where nobody sees it.
- `sync_memory_graph`, and the CLI when no service runs, ingest and remove right away and return counts.
- The graph takes one write at a time, because Graphiti saves what it read seconds earlier back by uuid. A sync waits for the ingest in flight, and the queue waits for the sync's current write.

### Stopping

Ctrl-C, `kill <pid>` (SIGTERM) and closing the terminal that runs the service (SIGHUP) all stop it the same way, for `serve` and `stdio` alike. The service logs `<name> stopped` when it is done. A service started with SIGHUP ignored, as `nohup` does, keeps ignoring it.

- Each connected client holds a `subscriptions/listen` request open. The service ends those streams first, which is the spec's graceful close, and clients listen again when the service is back. uvicorn's 3-second timeout then only cuts off a tool call still running.
- FalkorDB Lite runs a `redis-server` process that writes `graphiti.db` only on a timer. Closing the graph sends it `SHUTDOWN SAVE`, so the file is current and the process exits.
- A signal that arrives while the service is still opening the graph cancels the start and closes what was opened.
- Some terminals don't send a signal the service can catch. Closing a tab in the Claude desktop app's terminal panel SIGKILLs the service and every process it started. FalkorDB Lite's redis-server is detached from the service, so it survives that. When the graph opens, the engine starts a small watcher, detached the same way, that waits on a pipe the service holds open. However the service ends, the kernel closes its end of the pipe. The watcher then sends the redis-server `SHUTDOWN SAVE`, so `graphiti.db` is saved and nothing is left running a moment later. When the service stops the server itself, the watcher just exits. Each server the watcher stops, or fails to stop, gets a line in `watchdog.log` in the state folder. When the service's stderr is a file, as a launchd agent's log is, the line goes there too.

Older servers stopped cleanly only on Ctrl-C. After a `kill` or a closed terminal their redis-server kept running, and whatever killed it later, a logout for example, made it write its in-memory graph over `graphiti.db`. That graph could be older than the one on disk. Two things clean up after them:

- On start, before opening the graph, the engine looks for running FalkorDB Lite redis-servers working in its state folder with its `graphiti.db` as their database. One with no unsaved changes is stopped without saving. If exactly one has unsaved changes, it holds writes from a service that died, so it saves and then stops. If more than one has unsaved changes, the engine refuses to start and names them, since guessing would lose data. It also refuses when a server for its graph doesn't answer, since it may still be saving. The log says what was stopped.
- Opening the graph checks graph-state against the episodes actually in the graph. A memory marked ingested whose episode is gone is marked `missing`, and the start-up catch-up and `sync-graph` ingest it again. The log counts them.

The engine also deletes FalkorDB Lite's `graphiti.db.settings` before opening, so it never reattaches to a server it didn't start. In a copied state folder that file names the original vault's server.

### When the graph's redis-server goes away

Before each graph call the service checks that the redis-server it started is still running and its socket is still there. If either is gone, the service logs a warning, with the last line of the server's own log, and opens the graph again the way start-up does. It stops any server left for its graph, starts a new one with a new watcher, and marks memories whose episode the new server lacks as `missing`. Then it queues what the graph lacks, as start-up does: those memories, and any whose ingest failed while the server was gone. A call already running when the server went away returns its error, and the next call works.

Up to 0.1.3, every call after that failed until the service restarted. A server that had been stopped gave `Error 2 connecting to <socket>. No such file or directory.`, and one that crashed gave `Error 61 ... Connection refused.` On macOS the watcher caused the first case itself. It identified the service by its start time from psutil, and psutil 7.2 shifts that by a second whenever the boot time crosses a whole second. macOS's clock corrections cause that a few times a day. The watcher then took a running service for a dead one and stopped its server.

### Graph viewer

While the service runs, <http://127.0.0.1:PORT/graph> shows the Graphiti graph.

- Entities are circles sized by how many facts touch them. One line joins each pair of entities and carries every fact between them. The arrow shows the direction, and a line without an arrowhead has facts both ways.
- Only labels that fit are drawn, so zoom in to see more. Hover a node to light up its neighbours and the names of its facts.
- The chips at the top count entity kinds. Click one to highlight it. The relationship menu highlights the facts with one name.
- Search finds an entity. Enter selects the best match and frames it with its neighbours.
- Click a node or line to inspect it. A line lists each fact with its dates and the Markdown memories it came from.
- Double-click a node to show only it and its neighbours. Drag a node to move it.
- **Show history** adds invalidated and superseded facts as fainter lines.

The page is read-only and answers only when the `Host` header is localhost, which blocks DNS-rebinding pages from reading memories. It is a plain web page, not an MCP tool, so agents still see only the memory API. It renders with [Sigma.js](https://www.sigmajs.org/) and lays the graph out with ForceAtlas2 from graphology, loaded as pinned ES modules from jsDelivr. The graph data never leaves the machine.

### Timings

The service writes one row per operation to `metrics.sqlite3`: the operation (the MCP tool name, `graph_ingest` for one background ingest, or `graph_view` for `/graph.json`), the total time, the part spent in Graphiti and its model calls (`graph_ms`), the rest (`store_ms`), the number of searchable memories at the time, and for writes the content size. A search also records whether its graph facts came from the keyword index alone (`keyword_only`), and every row records the service's resident memory (`rss_mb`). An operation that raised, or whose graph step failed and fell back, keeps the error. Recording never fails the operation. A background ingest that skipped an unchanged memory isn't recorded.

`brain-engine metrics` reports the last 30 days. It gives p50, p90 and max per operation with the store and graph split. Then it gives the share of searches that got keyword-only facts, the service's median and peak memory, and the most frequent errors of the last 7 days, so a graph that fails every call shows up in one place. Last come the medians grouped by vault size, so a slowdown that comes with growth shows up as rising rows. Ingests also get Graphiti time per KB, because ingest time grows with the memory's size and only a rise per KB means the graph itself is slowing down.

`scripts/bench_store.py <vault> [sizes...]` answers the same question ahead of time. It copies the vault's Markdown into a temporary folder, pads it with renamed copies of its own memories up to each size, and times search, get, remember, edit and verify with Graphiti stubbed out. It never touches the vault and makes no OpenAI calls.

## Connecting clients

### Claude Code

Add a `.mcp.json` to the vault, or to any project that should see the memory:

```json
{
  "mcpServers": {
    "my-memory": {
      "type": "http",
      "url": "http://127.0.0.1:8766/mcp"
    }
  }
}
```

Claude Code asks once to approve it. For every project, use `claude mcp add --scope user --transport http my-memory http://127.0.0.1:8766/mcp`.

### Cursor

`.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "my-memory": {
      "url": "http://127.0.0.1:8766/mcp"
    }
  }
}
```

Enable it once under Cursor Settings, MCP.

### Gemini CLI

```bash
gemini mcp add --scope user --transport http my-memory http://127.0.0.1:8766/mcp
```

### ChatGPT

Not supported yet. ChatGPT can't reach `127.0.0.1`, so it needs the service behind a tunnel or another remote MCP route, and that needs authentication first.

### stdio

For a client that only speaks stdio:

```bash
uv run --project /path/to/vault brain-engine stdio --vault /path/to/vault
```

This starts a separate server inside the client's process. It takes the same lock, so it can't run alongside `serve` or another stdio client. Prefer the HTTP service.

## Agent skill

`skills/brain-engine/SKILL.md` is a skill for the agents that set up a vault, move one onto the engine, upgrade its pin or get its service running again. Agents that only use the memory need nothing beyond the vault's `instructions`. Copy the skill from the tag the vault pins into the folder your agent loads project skills from, and copy it again whenever you bump the pin:

```bash
mkdir -p .claude/skills/brain-engine
curl -fsSL https://raw.githubusercontent.com/LiorHalfon/brain-engine/<tag>/skills/brain-engine/SKILL.md \
  -o .claude/skills/brain-engine/SKILL.md
```

`.claude/skills/` is where Claude Code looks. Other agents have their own skills folder.

## The memory model

### Memory format

```markdown
---
type: decision
id: mem_abc123
title: Memory architecture
tags:
  - memory
status: draft
created_at: 2026-09-19T20:00:00Z
generated:
  by: claude-code/local
  at: 2026-09-19T20:00:00Z
verified_by_user: false
searchable: true
content_sha256: ...
sources:
  - resource: conversation:123
---

Markdown remains the source of truth. Graphiti is a derived temporal index.
```

### Retrieval

Agents search first and read second. `search_memory` returns compact current facts from the graph plus short Markdown snippets from FTS. The agent picks the one to three memories that matter and reads them with `get_memory`, which pages large memories so a long transcript can't enter the prompt in one call. Transcripts saved through `remember_session` are `searchable: false`. They are kept, but out of normal search.

### Duplicates

The store hashes normalized `type + content` before writing. An exact duplicate creates no file, no FTS row and no graph episode. Graph sync hashes the file body again, so hand edits are noticed even when the frontmatter hash is stale.

Graphiti resolves entities and deduplicates facts across episodes. The service also drops exact-duplicate facts before returning them.

### Contradictions and time

Don't overwrite a memory because reality changed. "The office opens at 9" in September and "the office opens at 10" in October are two memories and two episodes, and Graphiti marks the first fact as no longer valid. Three tools keep this straight:

- `remember` records something new: an event, a decision, a changed fact.
- `edit_memory` fixes the stored text itself, like a typo. It edits the file in place, clears verification and replaces the graph episode.
- `correct_memory` records that a memory was wrong. It writes a new memory with `corrects: <old id>` and marks the old one `status: superseded`, `superseded_by: <new id>`. The old episode stays in the graph so the history survives.

By default `search_memory` leaves out graph facts with `invalid_at` set, superseded memories, and graph facts whose every source memory is superseded or deleted, so a missed invalidation can't make an old source look current. `include_history=true` brings them back.

### Deleting a memory

A memory that must not be kept at all, not even as history, is deleted: remove its Markdown file. FTS drops it on its next call, and `search_memory` and `/graph` stop treating a fact as current once its every source is gone. The facts stay in the graph, and `include_history=true` still returns them, until the next `sync_memory_graph` removes the memory's episode and counts it in `removed`. That holds on every machine, so a `git pull` that brings the deletion, followed by `sync-graph`, cleans up the other machines too.

- Graphiti deletes the facts and entities only that memory produced. A fact other memories also support stays, sourced from them alone.
- Graphiti rewrites the summary of each entity the memory shared with other memories, so a removal makes a few OpenAI calls.
- A fact the deleted memory had invalidated stays invalidated. Only a graph rebuild brings it back.

Only a sync removes episodes. The service doesn't at start-up: a wrong removal costs a new ingest, and nobody is reading the result at that moment.

A sync keeps the graph when the Markdown folder looks wrong, and reports it as one entry in `errors` with no `memory_id`. Ingests still run.

- A file doesn't parse. It has no id, so it may hold any memory that looks deleted. The error names the files, and removals wait until they are fixed or gone. A fixed file needs no new ingest.
- The folder holds no memories at all, far more often a wrong `MEMORY_ROOT` than a vault whose every memory was deleted.
- More than 20 memories look deleted at once, as with a checkout on an older commit or a `MEMORY_ROOT` at a subfolder. Each one removed by mistake costs about 20 seconds of OpenAI calls to bring back, so the limit caps a mistake at about 7 minutes.

When the deletions are real, `sync-graph --allow-mass-removal`, or `sync_memory_graph` with `allow_mass_removal=true`, goes past the last two.

### Provenance and verification

Each memory records who wrote it (`generated.by`) and, optionally, where it came from (`sources`). `verified_by_user` stays false until a person confirms the memory and an agent calls `verify_memory`, which writes `verified.by: human:<MEMORY_HUMAN_ID>`. Any edit clears it.

### MCP tools

Always:

- `search_memory(query, limit=5, kind=None, include_history=false)`. Graph facts come from Graphiti's hybrid search, which needs OpenAI to embed the query. If that takes longer than 1.5 s, or fails, the facts come from the graph's keyword index alone, which is local. The late hybrid search still finishes in the background, so its connection to OpenAI stays open for the next search, and idle connections are kept for 5 minutes. If Graphiti is down, search returns FTS results and says why in `graph_error`.
- `get_memory(memory_id, offset=0, max_chars=8000)`.

With `MEMORY_ACCESS=read-write`: `remember`, `remember_session`, `edit_memory`, `correct_memory`, `verify_memory`, `sync_memory_graph`. Agents never get file-system write tools.

### Suggested agent rules

Put rules like these in the vault's `instructions` or in the agent's own instructions:

1. Search memory when history or decisions can help. Never load the whole vault.
2. Prefer current facts unless the user asks about history.
3. Fetch full memories only after search points to them.
4. When something new happens, call `remember` rather than rewriting history. Use `edit_memory` only for errors in the text.
5. Treat `verified_by_user=false` as useful but not confirmed.
6. Ask before storing sensitive material. Suggest candidate memories instead of bulk-importing.

## Changes from the per-vault servers

brain-engine replaces vault-specific servers that each ran their own copy of this code. If you ran one:

- Its own command is gone. Use `brain-engine <command> --vault <dir>`. MCP clients that connect over HTTP need no change, since the name, port and URL come from `brain.toml`.
- `MEMORY_ROOT` used to move both the Markdown and the state folder, which sat next to it. It now moves only the Markdown, and `state_dir` stays relative to the vault.
- The old servers found `memory/` relative to their own source files. The engine is installed as a package, so it finds the vault through `--vault`, `MEMORY_VAULT` or the current directory.
- The state folder's files keep their names and formats. A vault that points `state_dir` at its old folder keeps its index, graph and timings without re-ingesting anything. Keep the old server's name as `name` too, so clients see the same MCP server.

## Development

```bash
just install   # uv sync --extra graph --extra dev
just test
```

The tests need no network and no API key. They replace Graphiti with fakes where they can and start real FalkorDB Lite servers where the redis-server itself is under test. `AGENTS.md` has the code map.

## License

MIT
