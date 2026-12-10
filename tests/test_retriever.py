from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from memorymesh.memory.types import MemoryType
from memorymesh.schemas.memory import MemoryCreate
from memorymesh.schemas.retrieval import SearchRequest


async def test_search_empty_db_returns_empty(retriever):
    results = await retriever.search(SearchRequest(query="anything"))
    assert results == []


async def test_search_returns_results(retriever, store):
    await store.create(MemoryCreate(content="user prefers python", agent_id="a1"))
    await store.create(MemoryCreate(content="user dislikes java", agent_id="a1"))

    results = await retriever.search(
        SearchRequest(query="programming language preference", agent_id="a1", k=5)
    )
    assert len(results) > 0


async def test_search_scores_in_range(retriever, store):
    await store.create(MemoryCreate(content="some memory content", agent_id="a2"))
    results = await retriever.search(SearchRequest(query="memory", agent_id="a2"))
    for r in results:
        assert r.score >= 0.0
        assert r.rank >= 1


async def test_search_ranks_are_sequential(retriever, store):
    for i in range(5):
        await store.create(MemoryCreate(content=f"memory number {i}", agent_id="a3"))
    results = await retriever.search(SearchRequest(query="memory", agent_id="a3", k=5))
    assert [r.rank for r in results] == list(range(1, len(results) + 1))


async def test_search_agent_isolation(retriever, store):
    await store.create(MemoryCreate(content="agent1 secret data", agent_id="agent-1"))
    await store.create(MemoryCreate(content="agent2 secret data", agent_id="agent-2"))

    results = await retriever.search(SearchRequest(query="secret data", agent_id="agent-1"))
    agent_ids = {r.memory.agent_id for r in results}
    assert agent_ids == {"agent-1"}


async def test_search_all_agents_when_no_agent_id(retriever, store):
    await store.create(MemoryCreate(content="global memory alpha", agent_id="agent-x"))
    await store.create(MemoryCreate(content="global memory beta", agent_id="agent-y"))

    results = await retriever.search(SearchRequest(query="global memory", agent_id=None))
    agent_ids = {r.memory.agent_id for r in results}
    assert len(agent_ids) >= 2


async def test_search_respects_k_limit(retriever, store):
    for i in range(10):
        await store.create(MemoryCreate(content=f"item {i}", agent_id="klimit-agent"))

    results = await retriever.search(SearchRequest(query="item", agent_id="klimit-agent", k=3))
    assert len(results) <= 3


async def test_search_memory_type_filter(retriever, store):
    await store.create(
        MemoryCreate(
            content="episodic fact", agent_id="filter-agent", memory_type=MemoryType.EPISODIC
        )
    )
    await store.create(
        MemoryCreate(
            content="semantic fact", agent_id="filter-agent", memory_type=MemoryType.SEMANTIC
        )
    )

    results = await retriever.search(
        SearchRequest(query="fact", agent_id="filter-agent", memory_type=MemoryType.SEMANTIC)
    )
    for r in results:
        assert r.memory.memory_type == MemoryType.SEMANTIC


async def test_search_min_score_filter(retriever, store):
    await store.create(
        MemoryCreate(content="relevant content about python", agent_id="score-agent")
    )

    results = await retriever.search(
        SearchRequest(query="python", agent_id="score-agent", min_score=0.99)
    )
    for r in results:
        assert r.score >= 0.99


async def test_search_increments_access_count(retriever, store):
    m = await store.create(MemoryCreate(content="frequently accessed", agent_id="acc-agent"))
    assert m.access_count == 0

    await retriever.search(SearchRequest(query="frequently", agent_id="acc-agent"))
    updated = await store.get_by_id(m.id)
    assert updated is not None
    assert updated.access_count >= 1


async def test_get_graph_empty_agent(retriever):
    graph = await retriever.get_graph("no-such-agent")
    assert graph.nodes == []
    assert graph.edges == []


async def test_get_graph_nodes_have_correct_fields(retriever, store):
    await store.create(MemoryCreate(content="graph test node one", agent_id="graph-agent"))
    await store.create(MemoryCreate(content="graph test node two", agent_id="graph-agent"))

    graph = await retriever.get_graph("graph-agent", threshold=0.0)
    assert len(graph.nodes) == 2
    for node in graph.nodes:
        assert node.id is not None
        assert node.label is not None
        assert node.type in {"episodic", "semantic", "procedural", "preference"}
        assert 0.0 <= node.importance <= 1.0


async def test_get_graph_only_builds_edges_between_returned_nodes(retriever, db, mock_embedder):
    recent_ids = [f"recent-{i:04}" for i in range(1000)]
    shared_vector = mock_embedder.vector_to_bytes(np.array([1, 0], dtype=np.float32))
    zero_vector = mock_embedder.vector_to_bytes(np.zeros(2, dtype=np.float32))
    async with db.transaction() as conn:
        await conn.executemany(
            "INSERT INTO memories (id, agent_id, content, created_at, last_accessed) "
            "VALUES (?, 'graph-agent', ?, '2025-01-01', ?)",
            [("older", "older", "2025-01-01")]
            + [(memory_id, memory_id, "2025-01-02") for memory_id in recent_ids],
        )
        await conn.executemany(
            "INSERT INTO embeddings (memory_id, vector) VALUES (?, ?)",
            [(memory_id, shared_vector) for memory_id in ["older", *recent_ids[:2]]]
            + [(memory_id, zero_vector) for memory_id in recent_ids[2:]],
        )

    graph = await retriever.get_graph("graph-agent")

    assert [node.id for node in graph.nodes] == recent_ids
    assert [(edge.source, edge.target, edge.weight) for edge in graph.edges] == [
        (recent_ids[0], recent_ids[1], 1.0)
    ]


async def test_search_exclude_compressed(retriever, store):
    m = await store.create(MemoryCreate(content="compressed memory", agent_id="comp-agent"))
    await store._db.execute("UPDATE memories SET is_compressed = 1 WHERE id = ?", (m.id,))
    await store._db.commit()

    results = await retriever.search(
        SearchRequest(query="compressed", agent_id="comp-agent", include_compressed=False)
    )
    ids = {r.memory.id for r in results}
    assert m.id not in ids


class _SortedIndex:
    """Faithfully return scores ordered by similarity and IDs in insertion order."""

    def __init__(self, _dim):
        self.matrix = None

    def add(self, matrix):
        self.matrix = matrix

    def search(self, query, k):
        scores = query @ self.matrix.T
        ids = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, ids, axis=1), ids


@pytest.mark.parametrize("backend", ["numpy", "faiss-contract", "faiss-native"])
async def test_search_attaches_similarity_to_correct_memory(
    backend, store, retriever, mock_embedder, monkeypatch
):
    if backend == "numpy":
        monkeypatch.setitem(sys.modules, "faiss", None)
    elif backend == "faiss-contract":
        monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace(IndexFlatIP=_SortedIndex))
    else:
        pytest.importorskip("faiss")

    def vector(text):
        return np.array([0, 1] if text == "unrelated" else [1, 0], dtype=np.float32)

    mock_embedder.encode.side_effect = vector
    decoy = await store.create(MemoryCreate(content="unrelated", agent_id="rank"))
    match = await store.create(MemoryCreate(content="desired", agent_id="rank"))
    results = await retriever.search(
        SearchRequest(
            query="ask", agent_id="rank", semantic_weight=1, recency_weight=0, importance_weight=0
        )
    )
    assert [(hit.memory.id, hit.score) for hit in results] == [(match.id, 1.0), (decoy.id, 0.0)]


async def test_type_aware_retention_changes_ranking(store, retriever):
    episodic = await store.create(
        MemoryCreate(content="a", agent_id="retention", memory_type=MemoryType.EPISODIC)
    )
    procedural = await store.create(
        MemoryCreate(content="b", agent_id="retention", memory_type=MemoryType.PROCEDURAL)
    )
    old = (datetime.now(UTC).replace(tzinfo=None) - timedelta(days=30)).isoformat()
    async with store._db.transaction() as conn:
        await conn.execute(
            "UPDATE memories SET last_accessed = ? WHERE agent_id = ?", (old, "retention")
        )
    results = await retriever.search(
        SearchRequest(
            query="anything",
            agent_id="retention",
            semantic_weight=0,
            recency_weight=1,
            importance_weight=0,
        )
    )
    assert [result.memory.id for result in results] == [procedural.id, episodic.id]
    assert results[0].score > results[1].score
