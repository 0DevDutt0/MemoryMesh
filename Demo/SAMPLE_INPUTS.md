# MemoryMesh — Sample Inputs & Outputs

Run `memorymesh-api` before trying these requests with synthetic data. For requests that take a memory ID, use the ID returned when you stored the memory. If you are using a database created by an older release, follow the [database upgrade steps](../README.md#upgrading-an-existing-database).

---

## 1. Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "ok",
  "ts": "2026-06-15T14:00:00.123456+00:00"
}
```

---

## 2. Store Memories (all four types)

### 2a. Episodic memory — a time-stamped event
```bash
curl -X POST http://localhost:8000/v1/memories/ \
  -H "Content-Type: application/json" \
  -d '{
    "content": "On 15 June 2026, the user asked about async Python patterns and preferred asyncio over threading.",
    "agent_id": "assistant-dev",
    "session_id": "sess-abc123",
    "memory_type": "episodic",
    "importance": 0.7,
    "metadata": {"topic": "python", "session_date": "2026-06-15"}
  }'
```

**Response:**
```json
{
  "id": "3f8a1c2d-4e5b-6789-abcd-ef0123456789",
  "agent_id": "assistant-dev",
  "session_id": "sess-abc123",
  "memory_type": "episodic",
  "content": "On 15 June 2026, the user asked about async Python patterns and preferred asyncio over threading.",
  "summary": null,
  "importance": 0.7,
  "access_count": 0,
  "last_accessed": "2026-06-15T14:01:00.000000",
  "created_at": "2026-06-15T14:01:00.000000",
  "metadata": {"topic": "python", "session_date": "2026-06-15"},
  "is_compressed": false,
  "decay_score": 1.0,
  "superseded_by": null
}
```

### 2b. Semantic memory — a permanent fact
```bash
curl -X POST http://localhost:8000/v1/memories/ \
  -H "Content-Type: application/json" \
  -d '{
    "content": "Avery works on an internal scheduling assistant for a fictional research lab.",
    "agent_id": "assistant-dev",
    "memory_type": "semantic",
    "importance": 0.95,
    "metadata": {"category": "identity"}
  }'
```

**Response:**
```json
{
  "id": "a1b2c3d4-e5f6-7890-abcd-111222333444",
  "agent_id": "assistant-dev",
  "session_id": null,
  "memory_type": "semantic",
  "content": "Avery works on an internal scheduling assistant for a fictional research lab.",
  "summary": null,
  "importance": 0.95,
  "access_count": 0,
  "last_accessed": "2026-06-15T14:02:00.000000",
  "created_at": "2026-06-15T14:02:00.000000",
  "metadata": {"category": "identity"},
  "is_compressed": false,
  "decay_score": 1.0,
  "superseded_by": null
}
```

### 2c. Procedural memory — a skill or how-to
```bash
curl -X POST http://localhost:8000/v1/memories/ \
  -H "Content-Type: application/json" \
  -d '{
    "content": "To start the MemoryMesh API server: activate venv, then run `uvicorn memorymesh.api.main:app --reload --port 8000`. For the MCP server: `python -m memorymesh.mcp.server`. For the dashboard: `streamlit run dashboard/app.py`.",
    "agent_id": "assistant-dev",
    "memory_type": "procedural",
    "importance": 0.9,
    "metadata": {"project": "memorymesh", "category": "operations"}
  }'
```

**Response:**
```json
{
  "id": "b2c3d4e5-f6a7-8901-bcde-222333444555",
  "agent_id": "assistant-dev",
  "session_id": null,
  "memory_type": "procedural",
  "content": "To start the MemoryMesh API server: activate venv, then run `uvicorn memorymesh.api.main:app --reload --port 8000`. For the MCP server: `python -m memorymesh.mcp.server`. For the dashboard: `streamlit run dashboard/app.py`.",
  "summary": null,
  "importance": 0.9,
  "access_count": 0,
  "last_accessed": "2026-06-15T14:03:00.000000",
  "created_at": "2026-06-15T14:03:00.000000",
  "metadata": {"project": "memorymesh", "category": "operations"},
  "is_compressed": false,
  "decay_score": 1.0,
  "superseded_by": null
}
```

### 2d. Preference memory — a user pattern
```bash
curl -X POST http://localhost:8000/v1/memories/ \
  -H "Content-Type: application/json" \
  -d '{
    "content": "The user prefers concise, direct answers without preamble. He dislikes verbose explanations. He favours code examples over theory. He uses dark mode in all editors.",
    "agent_id": "assistant-dev",
    "memory_type": "preference",
    "importance": 0.85,
    "metadata": {"category": "communication_style"}
  }'
```

**Response:**
```json
{
  "id": "c3d4e5f6-a7b8-9012-cdef-333444555666",
  "agent_id": "assistant-dev",
  "session_id": null,
  "memory_type": "preference",
  "content": "The user prefers concise, direct answers without preamble. He dislikes verbose explanations. He favours code examples over theory. He uses dark mode in all editors.",
  "summary": null,
  "importance": 0.85,
  "access_count": 0,
  "last_accessed": "2026-06-15T14:04:00.000000",
  "created_at": "2026-06-15T14:04:00.000000",
  "metadata": {"category": "communication_style"},
  "is_compressed": false,
  "decay_score": 1.0,
  "superseded_by": null
}
```

---

## 3. Batch Store (multiple memories in one call)

```bash
curl -X POST http://localhost:8000/v1/memories/batch \
  -H "Content-Type: application/json" \
  -d '{
    "memories": [
      {
        "content": "The user uses Python 3.13, FastAPI, and aiosqlite for backend work.",
        "agent_id": "assistant-dev",
        "memory_type": "semantic",
        "importance": 0.8
      },
      {
        "content": "Avery prefers pytest with asyncio_mode=auto and mocks provider clients in tests.",
        "agent_id": "assistant-dev",
        "memory_type": "preference",
        "importance": 0.75
      },
      {
        "content": "The user mentioned he is building an AI memory infrastructure project called MemoryMesh.",
        "agent_id": "assistant-dev",
        "memory_type": "episodic",
        "importance": 0.9,
        "metadata": {"project": "MemoryMesh"}
      }
    ]
  }'
```

The response contains three `MemoryResponse` objects in request order. The batch saves all memories and embeddings in one transaction. A failed write rolls back the batch.

---

## 4. Semantic Search (Hybrid Retrieval)

```bash
curl -X POST http://localhost:8000/v1/memories/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "how does the user like to communicate and what are his preferences?",
    "agent_id": "assistant-dev",
    "k": 5,
    "min_score": 0.3,
    "semantic_weight": 0.5,
    "recency_weight": 0.3,
    "importance_weight": 0.2
  }'
```

Selected response fields appear below.
```json
[
  {
    "memory": {
      "id": "c3d4e5f6-a7b8-9012-cdef-333444555666",
      "agent_id": "assistant-dev",
      "memory_type": "preference",
      "content": "The user prefers concise, direct answers without preamble...",
      "importance": 0.85,
      "access_count": 0,
      "decay_score": 0.998,
      "is_compressed": false
    },
    "score": 0.821,
    "rank": 1
  },
  {
    "memory": {
      "id": "3f8a1c2d-4e5b-6789-abcd-ef0123456789",
      "agent_id": "assistant-dev",
      "memory_type": "episodic",
      "content": "On 15 June 2026, the user asked about async Python patterns...",
      "importance": 0.7,
      "access_count": 0,
      "decay_score": 0.998,
      "is_compressed": false
    },
    "score": 0.612,
    "rank": 2
  }
]
```

The default score combines semantic similarity, retention, and importance with an access-count boost. Search records an access for each returned memory by default. The response shows each memory's state before that access.

---

## 5. Filter Search Results

### Filter by memory type

```bash
curl -X POST http://localhost:8000/v1/memories/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "how to start the server",
    "agent_id": "assistant-dev",
    "memory_type": "procedural",
    "k": 3
  }'
```

This request considers only `procedural` memories.

### Preview one session without recording access

This request recalls the episode stored in step 2a. `session_id` matches the exact conversation ID. `read_only` leaves access counts, last-access times, retention snapshots, and the access log alone. [Example response](sample_outputs.json)

```bash
curl -X POST http://localhost:8000/v1/memories/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "what approach did the user prefer for async Python?",
    "agent_id": "assistant-dev",
    "session_id": "sess-abc123",
    "read_only": true,
    "k": 3
  }'
```

---

## 6. Get a Specific Memory by ID

```bash
curl http://localhost:8000/v1/memories/3f8a1c2d-4e5b-6789-abcd-ef0123456789
```

**Response:** Full `MemoryResponse` object.

---

## 7. Update a Memory

```bash
curl -X PATCH http://localhost:8000/v1/memories/3f8a1c2d-4e5b-6789-abcd-ef0123456789 \
  -H "Content-Type: application/json" \
  -d '{
    "importance": 0.95,
    "metadata": {"topic": "python", "session_date": "2026-06-15", "reviewed": true}
  }'
```

**Response:** Updated `MemoryResponse` (note: content unchanged, importance + metadata updated, embedding re-computed if content changed).

---

## 8. List All Memories for an Agent

```bash
curl "http://localhost:8000/v1/memories/agent/assistant-dev?limit=20&offset=0"
```

Filter by type:
```bash
curl "http://localhost:8000/v1/memories/agent/assistant-dev?memory_type=semantic&limit=50"
```

---

## 9. Memory Graph (Semantic Network)

```bash
curl -X POST "http://localhost:8000/v1/memories/agent/assistant-dev/graph?threshold=0.75"
```

**Response:**
```json
{
  "nodes": [
    {
      "id": "a1b2c3d4-e5f6-7890-abcd-111222333444",
      "label": "Avery works on an internal scheduling assistant for a fictio…",
      "type": "semantic",
      "importance": 0.95,
      "content": "Avery works on an internal scheduling assistant for a fictional research lab.",
      "decay_score": 0.998,
      "is_compressed": false
    },
    {
      "id": "3f8a1c2d-4e5b-6789-abcd-ef0123456789",
      "label": "On 15 June 2026, the user asked about async Python patterns …",
      "type": "episodic",
      "importance": 0.7,
      "content": "On 15 June 2026, the user asked about async Python patterns and preferred asyncio over threading.",
      "decay_score": 0.998,
      "is_compressed": false
    }
  ],
  "edges": [
    {
      "source": "a1b2c3d4-e5f6-7890-abcd-111222333444",
      "target": "3f8a1c2d-4e5b-6789-abcd-ef0123456789",
      "weight": 0.812
    }
  ]
}
```

The graph includes up to 1,000 of the agent's most recently accessed memories. Edges join displayed nodes whose cosine similarity reaches the threshold.

---

## 10. Statistics

```bash
curl http://localhost:8000/v1/stats
```

**Response:**
```json
{
  "total_memories": 7,
  "compressed_memories": 0,
  "by_type": {
    "episodic": 2,
    "semantic": 2,
    "procedural": 1,
    "preference": 2
  },
  "avg_decay_score": 0.9981,
  "total_agents": 1
}
```

---

## 11. Tier-1 Compression (Single Memory, Groq)

```bash
curl -X POST http://localhost:8000/v1/compress/memory/3f8a1c2d-4e5b-6789-abcd-ef0123456789/tier1
```

**Response:**
```json
{
  "memory_id": "3f8a1c2d-4e5b-6789-abcd-ef0123456789",
  "summary": "User explored async Python patterns on 2026-06-15, expressing a preference for asyncio over threading-based concurrency."
}
```

The memory keeps its original content and gains a summary. `is_compressed` becomes `true`, and the compression log also records the original content.

---

## 12. Tier-2 Cluster Merge (Multiple Episodic → 1 Semantic, Mistral)

Run this after storing at least three eligible episodes for the agent.

```bash
curl -X POST "http://localhost:8000/v1/compress/agent/assistant-dev/tier2?max_memories=10"
```

**Response:**
```json
{
  "agent_id": "assistant-dev",
  "new_semantic_memory_id": "d4e5f6a7-b8c9-0123-defa-444555666777"
}
```

The merge synthesizes up to 10 of the oldest eligible episodes into a `semantic` memory with `importance=0.8`. Agent-wide search returns the synthesis. The original episodes remain available by ID or through session-scoped search.

---

## 13. Run Compression and View History

Run the age-based compression pass for configured providers.

```bash
curl -X POST http://localhost:8000/v1/compress/trigger
```

Read recent compression entries.

```bash
curl "http://localhost:8000/v1/compress/log?limit=10"
```

**Response:**
```json
[
  {
    "id": "e5f6a7b8-...",
    "memory_id": "3f8a1c2d-...",
    "original_content": "On 15 June 2026, the user asked about async Python patterns...",
    "compressed_at": "2026-06-15T14:30:00.000000",
    "model_used": "llama-3.1-8b-instant"
  }
]
```

---

## 14. Delete a Memory

```bash
curl -X DELETE http://localhost:8000/v1/memories/3f8a1c2d-4e5b-6789-abcd-ef0123456789
```

**Response:** `204 No Content`

---

## 15. MCP Tool Calls (JSON-RPC over stdio)

Use the following arguments with the named MCP tools.

### store_memory
```json
{
  "name": "store_memory",
  "arguments": {
    "content": "The user asked me to remember that he prefers pytest-asyncio for testing.",
    "agent_id": "claude-assistant",
    "session_id": "testing-chat",
    "memory_type": "preference",
    "importance": 0.8
  }
}
```

**Tool response:**
```json
{"id": "uuid-here", "status": "stored", "type": "preference"}
```

### retrieve_memories
```json
{
  "name": "retrieve_memories",
  "arguments": {
    "query": "what are the user's testing preferences?",
    "agent_id": "claude-assistant",
    "session_id": "testing-chat",
    "read_only": true,
    "k": 3
  }
}
```

**Tool response:**
```json
[
  {
    "id": "uuid-here",
    "content": "The user asked me to remember that he prefers pytest-asyncio for testing.",
    "type": "preference",
    "score": 0.892,
    "rank": 1,
    "importance": 0.8,
    "is_compressed": false,
    "summary": null
  }
]
```

### get_memory_stats
```json
{"name": "get_memory_stats", "arguments": {}}
```

**Tool response:**
```json
{
  "total_memories": 12,
  "compressed_memories": 3,
  "by_type": {"episodic": 4, "semantic": 4, "procedural": 2, "preference": 2},
  "avg_decay_score": 0.9743,
  "total_agents": 2
}
```

---

## Decay Score Examples

| Memory Age | Type | Importance | Accesses | Decay Score |
|-----------|------|------------|----------|-------------|
| 0 days    | any  | 0.5        | 0        | 1.000       |
| 7 days    | episodic | 0.5   | 0        | 0.627       |
| 7 days    | semantic | 0.5   | 0        | 0.792       |
| 30 days   | episodic | 0.5   | 0        | 0.135       |
| 30 days   | procedural | 0.9 | 10      | 0.787       |
| 90 days   | semantic | 0.9   | 20       | 0.391       |
| 90 days   | episodic | 0.3   | 1        | 0.006       |

These values use the default decay rate of 0.1. Retention is `R = exp(-t / S)`, where `S = (1/λ) × type_multiplier × (1 + importance) × (1 + log(1+accesses) × 0.5)`.

---

## Python Client Example

```python
import httpx
import asyncio

API = "http://localhost:8000/v1"

async def demo():
    async with httpx.AsyncClient() as client:
        # Store a memory
        r = await client.post(f"{API}/memories/", json={
            "content": "User prefers FastAPI over Flask for async workloads.",
            "agent_id": "my-agent",
            "session_id": "backend-chat",
            "memory_type": "preference",
            "importance": 0.9,
        })
        r.raise_for_status()
        mem = r.json()
        print(f"Stored: {mem['id']}")

        # Search for it
        r2 = await client.post(f"{API}/memories/search", json={
            "query": "what web framework does the user prefer?",
            "agent_id": "my-agent",
            "session_id": "backend-chat",
            "read_only": True,
            "k": 5,
        })
        r2.raise_for_status()
        results = r2.json()
        for result in results:
            print(f"[{result['rank']}] {result['score']:.3f} — {result['memory']['content'][:80]}")

asyncio.run(demo())
```
