# MemoryMesh — Sample Inputs & Outputs

A complete walkthrough of every API endpoint with real request/response payloads.
Run `uvicorn memorymesh.api.main:app --reload` before executing these examples.

---

## 1. Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "ok",
  "ts": "2026-06-15T14:00:00.123456"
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
  "decay_score": 1.0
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
  "decay_score": 1.0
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
  "decay_score": 1.0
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
  "decay_score": 1.0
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

**Response:** Array of 3 `MemoryResponse` objects (same shape as above).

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

**Response:**
```json
[
  {
    "memory": {
      "id": "c3d4e5f6-a7b8-9012-cdef-333444555666",
      "agent_id": "assistant-dev",
      "memory_type": "preference",
      "content": "The user prefers concise, direct answers without preamble...",
      "importance": 0.85,
      "access_count": 1,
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
      "access_count": 1,
      "decay_score": 0.998,
      "is_compressed": false
    },
    "score": 0.612,
    "rank": 2
  }
]
```

> **Note:** `score` is a weighted blend: `0.5 * cosine_similarity + 0.3 * recency + 0.2 * importance`.  
> Each retrieved memory's `access_count` is incremented automatically.

---

## 5. Search with Memory-Type Filter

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

Only `procedural` memories are considered — facts and episodes are excluded.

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
      "id": "a1b2c3d4-...",
      "label": "Avery works on an internal scheduling assistant…",
      "type": "semantic",
      "importance": 0.95,
      "content": "Avery works on an internal scheduling assistant for a fictional research lab.",
      "decay_score": 0.998,
      "is_compressed": false
    }
  ],
  "edges": [
    {
      "source": "a1b2c3d4-...",
      "target": "b2c3d4e5-...",
      "weight": 0.812
    }
  ]
}
```

> Edges appear only where cosine similarity ≥ threshold (0.75). Visualised in the Streamlit dashboard.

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

The original content is preserved in `compression_log`. `is_compressed` → `true`.

---

## 12. Tier-2 Cluster Merge (Multiple Episodic → 1 Semantic, Mistral)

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

Up to 10 of the oldest eligible episodic memories are merged into a single `semantic` memory with `importance=0.8`. The original episodes remain available by ID. Search returns the synthesis and omits the superseded episodes.

---

## 13. Compression Log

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

The MCP server exposes the same operations as structured tool calls.
Below are the logical inputs as an LLM would send them:

### store_memory
```json
{
  "name": "store_memory",
  "arguments": {
    "content": "The user asked me to remember that he prefers pytest-asyncio for testing.",
    "agent_id": "claude-assistant",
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
| 7 days    | episodic | 0.5   | 0        | 0.703       |
| 7 days    | semantic | 0.5   | 0        | 0.837       |
| 30 days   | episodic | 0.5   | 0        | 0.135       |
| 30 days   | procedural | 0.9 | 10      | 0.912       |
| 90 days   | semantic | 0.9   | 20       | 0.831       |
| 90 days   | episodic | 0.3   | 1        | 0.003       |

> Formula: `R = exp(-t / S)` where `S = (1/λ) × type_multiplier × (1 + importance) × (1 + log(1+accesses) × 0.5)`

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
            "memory_type": "preference",
            "importance": 0.9,
        })
        mem = r.json()
        print(f"Stored: {mem['id']}")

        # Search for it
        r2 = await client.post(f"{API}/memories/search", json={
            "query": "what web framework does the user prefer?",
            "agent_id": "my-agent",
            "k": 5,
        })
        results = r2.json()
        for result in results:
            print(f"[{result['rank']}] {result['score']:.3f} — {result['memory']['content'][:80]}")

asyncio.run(demo())
```
