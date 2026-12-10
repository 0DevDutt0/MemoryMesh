# MemoryMesh

![MemoryMesh banner showing episodic, semantic, procedural, and preference memory](Demo/Thumbnail.png)

[![CI](https://github.com/0DevDutt0/MemoryMesh/actions/workflows/ci.yml/badge.svg)](https://github.com/0DevDutt0/MemoryMesh/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](https://www.python.org/)
[![MIT License](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

MemoryMesh is a local-first memory server for AI agents. An agent can save a user preference over REST, restart the service, and recall the same record over MCP. Both interfaces use the same SQLite store and rank memories by meaning, retention, and importance.

[Watch the 25-second demo](Demo/demo.mp4).

The demo below runs the REST app and a separate MCP process against the same database. It checks that read-only recall ranks the original preference first, excludes a matching record from another session, and leaves the access count at zero.

![Terminal capture of the offline MemoryMesh demo saving a preference over REST, restarting the API, and recalling the same memory over MCP](Demo/persistence.gif)

Captures of every phase are in the [demo walkthrough](#demo-walkthrough).

## Quickstart

Requires Python 3.11 or later. Run these commands from the repository root in your virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m Demo.persistence
```

In PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

The offline demo uses deterministic embeddings and a temporary SQLite database. Add `--real-model` to run the same flow with the configured embedding model. Both modes run without LLM provider keys.

To store and search your own memories, start the API and open [Swagger UI](http://127.0.0.1:8000/docs).

```bash
memorymesh-api
```

The first real startup downloads the configured Sentence Transformers model to the local cache. The default is `BAAI/bge-large-en-v1.5`. CPU inference works, and the first download and load can take time. Set `EMBEDDING_MODEL` before populating a database. Use a fresh `DB_PATH` when changing models. Existing installations can follow the [upgrade steps](#upgrading-an-existing-database).

Try this from a second terminal.

```bash
curl -X POST http://127.0.0.1:8000/v1/memories/ \
  -H 'Content-Type: application/json' \
  -d '{"agent_id":"demo-agent","session_id":"demo-session","memory_type":"preference","content":"The user prefers concise bullet points."}'

curl -X POST http://127.0.0.1:8000/v1/memories/search \
  -H 'Content-Type: application/json' \
  -d '{"agent_id":"demo-agent","session_id":"demo-session","read_only":true,"query":"How should I format my response?","k":1}'
```

The calls above use Bash quoting. PowerShell users can run the demo unchanged or use Swagger UI for the two requests. [More requests](Demo/SAMPLE_INPUTS.md) and the [REST walkthrough script](Demo/quickstart.py) cover batch writes, session recall, graphs, and updates.

## MCP setup

Add the following server to your MCP client. Set command to the Python executable in your project environment. Use the same absolute `DB_PATH` and `EMBEDDING_MODEL` as the REST server. Install the package in that environment first.

```json
{
  "mcpServers": {
    "memorymesh": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "memorymesh.mcp.server"],
      "env": {
        "DB_PATH": "/absolute/path/to/memorymesh.db",
        "EMBEDDING_MODEL": "BAAI/bge-large-en-v1.5"
      }
    }
  }
}
```

On Windows, use the virtual environment’s `Scripts\python.exe` path and escape backslashes in JSON. You can start the server directly with `memorymesh-mcp`.

| Tool | Purpose |
| --- | --- |
| `store_memory` | Store a typed memory with an importance score |
| `retrieve_memories` | Find ranked, compact context with optional session and read-only settings |
| `get_memory_source` | Read the original content and provenance by ID |
| `update_memory` | Edit content, importance, or metadata |
| `delete_memory` | Delete a memory |
| `list_memories` | Browse previews and see which sources were superseded |
| `get_memory_stats` | Inspect memory counts and average retention |
| `compress_agent_memories` | Synthesize a batch of episodes with Tier 2 |

## Demo walkthrough

The phase images show results from runs against isolated databases containing synthetic memories. The terminal, API, and dashboard panels are rendered from captured output, the OpenAPI schema, and Streamlit interactions.

### Save, restart, recall

`python -m Demo.persistence` saves a batch through REST, restarts the app on the same SQLite file, and recalls the preference from a separate MCP process. The 8-character ID is the same in the REST and MCP lines.

<details>
<summary>The five stages, one capture each</summary>

![Stage 1: the command and the demo banner](Demo/demo-01-start.png)

![Stage 2: the REST app saves the preference and prints its ID](Demo/demo-02-rest-save.png)

![Stage 3: the app restarts and returns the same memory ID](Demo/demo-03-restart.png)

![Stage 4: a separate MCP process asks the question and recalls the same ID](Demo/demo-04-mcp-recall.png)

![Stage 5: the PASS line, showing one memory survived a restart and crossed transports](Demo/demo-05-pass.png)

</details>

### REST API

Start the API with `memorymesh-api` and open `/docs`. Swagger UI lists 14 operations under health, memories, compression and default.

![Operation list rendered from the current MemoryMesh OpenAPI schema](Demo/demo-06-swagger-ui.png)

The quickstart search also runs from Swagger UI. The captured request uses read-only search and the `response-style` session. For "How should I format my response?" the preference memory ranks first.

![REST session search showing the request body and selected fields from the 200 response](Demo/demo-07-rest-search.png)

### MCP

A scripted MCP client starts `python -m memorymesh.mcp.server` over stdio against the same database. It lists the eight tools, then runs read-only recall in the same session. The preference stored through REST ranks first.

![Transcript of an MCP session: initialize, tools/list, retrieve_memories and get_memory_stats](Demo/demo-08-mcp-session.png)

### Dashboard

Start it with `streamlit run dashboard/app.py` while the API is running.

**Search Explorer** runs queries with adjustable weights and an optional Session ID. Read-only search is on by default, so exploring results does not record accesses or refresh retention. Turn it off to test how access affects ranking. The store form also accepts a session ID.

![Dashboard Search Explorer showing ranked results for the query](Demo/demo-09-dashboard-search.png)

**Memory Graph** displays up to 1,000 memories for the selected agent, ordered by most recent access. Color shows the memory type, size follows importance, and an edge joins two displayed memories whose cosine similarity reaches the threshold (0.80 here).

![Memory Graph with nine nodes, ten edges, and a color legend](Demo/demo-10-dashboard-graph.png)

**Compression Monitor** lists each compression with the model used and the original text. This capture shows an entry saved during a Tier 1 run with the simulated `demo-offline` provider.

![Dashboard Compression Monitor with one Tier 1 entry expanded](Demo/demo-11-dashboard-compression.png)

**Decay Visualizer** plots a retention curve for each memory type from the importance, access count and decay rate you choose, with a stability table underneath.

![Four retention curves rendered from the Decay Visualizer's default settings](Demo/demo-12-dashboard-decay.png)

## How it works

```mermaid
flowchart LR
    Client["Agent or dashboard"] --> REST["FastAPI · REST"]
    MCPClient["MCP client"] --> MCP["MCP · stdio"]
    REST --> Store["Store · search · compression"]
    MCP --> Store
    Store --> SQLite["SQLite in WAL mode"]
    Store --> Embeddings["Local sentence embeddings"]
    Store --> Ranking["Cosine similarity + retention + importance"]
    Store -. optional .-> Providers["Groq and Mistral"]
```

Three design choices keep the core easy to run and verify.

- **One store across two interfaces.** FastAPI and MCP reuse the same persistence and retrieval code. SQLite in WAL mode lets the two processes share a local database. The [transport test](tests/test_transports.py) checks that compact search results and original records agree across interfaces.
- **Ranking with a testable outcome.** Semantic similarity, retention, and importance contribute explicit scores. The [retrieval tests](tests/test_retriever.py) check which memory wins in NumPy and FAISS and verify that memory type changes retention at the same age.
- **Compact context with provenance.** Search sends summaries by default. Source records remain available by ID. When two processes attempt the same merge, the database commits only one result. The [compression tests](tests/test_compressor.py) cover overlapping merges, rollback, and legacy data.

| Memory type | Example | Retention multiplier |
| --- | --- | ---: |
| Episodic | The user discussed an async migration yesterday | 1.0 |
| Semantic | The migration targets PostgreSQL | 2.0 |
| Procedural | How to run a migration in staging | 3.0 |
| Preference | The user prefers answers in bullet points | 2.5 |

Search blends cosine similarity (0.5), retention (0.3), and importance with an access-count boost (0.2). The retention term follows an Ebbinghaus-style curve based on days since access. Memory type, importance, and past accesses determine how quickly it falls. The API takes per-query weights under `semantic_weight`, `recency_weight`, and `importance_weight`. Here `recency_weight` controls the retention term. REST refreshes stored retention snapshots for the dashboard every six hours by default. Search computes retention at request time.

SQLite stores the text and embedding vectors. Search uses NumPy by default. Install the vector extra to use FAISS `IndexFlatIP` for exact cosine scoring.

### Optional compression

```bash
python -m pip install -e ".[compression]"
```

Set `GROQ_API_KEY` for Tier 1 and `MISTRAL_API_KEY` for Tier 2. The relevant memory text is sent to that provider when a compression operation runs.

- **Tier 1** saves a shorter summary when the provider produces one. Search returns it as content, and the original remains searchable by its embedding. Fetch the source with `GET /v1/memories/{id}` or the MCP `get_memory_source` tool. Set `include_source` to true to return the original and summary together for a Tier 1 search hit.
- **Tier 2** synthesizes at least three episodic memories into one semantic memory, with source IDs in its metadata. Agent-wide search returns the synthesis. Superseded episodes remain available by ID and through session-scoped search. Editing or deleting a source removes its synthesis and makes the other sources eligible for agent-wide recall and future merges.
- **Run on demand.** Trigger an age-based pass with `POST /v1/compress/trigger`, use a single-memory or agent endpoint, or run Tier 2 from MCP. The age-based pass considers both creation time and last access. Schedule the trigger externally if you want nightly runs. The log records source text and provider model for completed compressions.

### Optional dashboard

```bash
python -m pip install -e ".[dashboard]"
streamlit run dashboard/app.py
```

Run the API on its default port, then open the [dashboard](http://localhost:8501) for search, memory graphs, compression history, and retention curves.

## REST endpoints

| Purpose | Endpoints |
| --- | --- |
| Write and read memories | POST /v1/memories/, POST /v1/memories/batch, `GET /v1/memories/{id}` |
| Edit or delete a memory | PATCH /v1/memories/{id}, DELETE /v1/memories/{id} |
| Search and inspect | POST /v1/memories/search, GET /v1/memories/agent/{id}, POST /v1/memories/agent/{id}/graph |
| Compress and audit | `POST /v1/compress/trigger`, POST /v1/compress/memory/{id}/tier1, POST /v1/compress/agent/{id}/tier2, GET /v1/compress/log |
| Health and stats | GET /health, GET /v1/stats |

Batch creation stores all memories and their embeddings in one SQLite transaction. If any write fails, the batch is rolled back. Successful responses return the memories in request order.

REST search and the MCP `retrieve_memories` tool both accept `read_only: true` to skip access counts, retention refreshes, and access logging. Set `session_id` to match an exact session, optionally with an `agent_id`. Session search includes original episodes superseded by agent-wide synthesis, so it can recall conversation details without including a synthesis that spans sessions.

## Configuration and deployment

The REST CLI binds to `127.0.0.1:8000` by default. REST and MCP are intended for a trusted local environment. Agent IDs filter records and do not authenticate callers. Keep the service on loopback for local use. A shared deployment needs authentication and authorization that scope access to each caller’s data.

Set options with environment variables or copy [.env.example](.env.example) to `.env`. `DB_PATH` defaults to `memorymesh.db` relative to the working directory. For REST and MCP, use the same absolute `DB_PATH` and embedding model. A database and its WAL can contain stored content, query text, and compression history. Use an isolated database with synthetic content for public demos.

### Upgrading an existing database

REST and MCP check the configured model name and the loaded model's vector dimension against the values stored in SQLite. A fresh database records both on first startup. Subsequent startups require the same pair.

If your database contains embeddings from an earlier release, confirm which model generated them and set `EMBEDDING_MODEL` to that model. Set `ADOPT_LEGACY_EMBEDDINGS=true` in `.env` or the server's environment for one startup. MemoryMesh checks every stored vector's size before recording the model. Remove the setting after startup succeeds. If the original model is unknown, you can keep the existing file and point `DB_PATH` to a new database.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m Demo.persistence
```

The test suite uses synthetic data and mocked providers. CI runs the persistence demo and tests on Linux and Windows. To also run the native FAISS regression locally, install `.[dev,vector]`.

MIT licensed. Built by [Devdutt S](https://github.com/0DevDutt0).

