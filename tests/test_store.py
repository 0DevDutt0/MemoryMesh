from __future__ import annotations

import pytest

from memorymesh.memory.types import MemoryType
from memorymesh.schemas.memory import MemoryCreate, MemoryUpdate


async def test_create_returns_response(store):
    memory = await store.create(
        MemoryCreate(content="The user prefers dark mode UI", agent_id="agent-001")
    )
    assert memory.id is not None
    assert memory.content == "The user prefers dark mode UI"
    assert memory.agent_id == "agent-001"
    assert memory.memory_type == MemoryType.EPISODIC
    assert memory.importance == 0.5
    assert memory.access_count == 0
    assert memory.is_compressed is False
    assert memory.decay_score == 1.0


async def test_get_by_id_roundtrip(store):
    created = await store.create(MemoryCreate(content="round trip", agent_id="a1"))
    fetched = await store.get_by_id(created.id)
    assert fetched is not None
    assert fetched.id == created.id
    assert fetched.content == "round trip"


async def test_get_by_id_missing_returns_none(store):
    result = await store.get_by_id("00000000-0000-0000-0000-000000000000")
    assert result is None


async def test_update_content(store):
    m = await store.create(MemoryCreate(content="old content", agent_id="a1"))
    updated = await store.update(m.id, MemoryUpdate(content="new content"))
    assert updated is not None
    assert updated.content == "new content"
    assert updated.id == m.id


async def test_update_importance(store):
    m = await store.create(MemoryCreate(content="important", agent_id="a1"))
    updated = await store.update(m.id, MemoryUpdate(importance=0.9))
    assert updated is not None
    assert updated.importance == pytest.approx(0.9)


async def test_update_metadata(store):
    m = await store.create(MemoryCreate(content="meta test", agent_id="a1"))
    updated = await store.update(m.id, MemoryUpdate(metadata={"key": "value", "num": 42}))
    assert updated is not None
    assert updated.metadata == {"key": "value", "num": 42}


async def test_update_nonexistent_returns_none(store):
    result = await store.update("nonexistent-id", MemoryUpdate(content="x"))
    assert result is None


async def test_delete_returns_true(store):
    m = await store.create(MemoryCreate(content="to delete", agent_id="a1"))
    assert await store.delete(m.id) is True
    assert await store.get_by_id(m.id) is None


async def test_delete_nonexistent_returns_false(store):
    assert await store.delete("nonexistent-id") is False


async def test_list_by_agent_returns_all(store):
    await store.create(MemoryCreate(content="m1", agent_id="list-agent"))
    await store.create(MemoryCreate(content="m2", agent_id="list-agent"))
    await store.create(MemoryCreate(content="m3", agent_id="other-agent"))

    results = await store.list_by_agent("list-agent")
    assert len(results) == 2
    assert all(m.agent_id == "list-agent" for m in results)


async def test_list_by_agent_type_filter(store):
    await store.create(
        MemoryCreate(content="ep", agent_id="type-agent", memory_type=MemoryType.EPISODIC)
    )
    await store.create(
        MemoryCreate(content="sem", agent_id="type-agent", memory_type=MemoryType.SEMANTIC)
    )
    await store.create(
        MemoryCreate(content="proc", agent_id="type-agent", memory_type=MemoryType.PROCEDURAL)
    )

    episodic = await store.list_by_agent("type-agent", memory_type=MemoryType.EPISODIC)
    assert len(episodic) == 1
    assert episodic[0].content == "ep"

    semantic = await store.list_by_agent("type-agent", memory_type=MemoryType.SEMANTIC)
    assert len(semantic) == 1


async def test_record_access_increments_count(store):
    m = await store.create(MemoryCreate(content="accessed", agent_id="a1"))
    await store.record_access(m.id, "a1", "test query")
    updated = await store.get_by_id(m.id)
    assert updated is not None
    assert updated.access_count == 1

    await store.record_access(m.id, "a1", "second query")
    updated2 = await store.get_by_id(m.id)
    assert updated2 is not None
    assert updated2.access_count == 2


async def test_load_all_embeddings_shape(store, mock_embedder):
    await store.create(MemoryCreate(content="embed1", agent_id="emb-agent"))
    await store.create(MemoryCreate(content="embed2", agent_id="emb-agent"))
    await store.create(MemoryCreate(content="embed3", agent_id="other"))

    matrix, ids = await store.load_all_embeddings("emb-agent")
    assert matrix.shape == (2, 1024)
    assert len(ids) == 2


async def test_load_all_embeddings_empty(store):
    matrix, ids = await store.load_all_embeddings("no-such-agent")
    assert len(ids) == 0
    assert matrix.shape[0] == 0


async def test_get_stats(store):
    await store.create(MemoryCreate(content="s1", agent_id="stats-agent"))
    await store.create(
        MemoryCreate(content="s2", agent_id="stats-agent", memory_type=MemoryType.SEMANTIC)
    )
    stats = await store.get_stats()
    assert stats["total_memories"] >= 2
    assert "by_type" in stats
    assert stats["total_agents"] >= 1


async def test_session_id_stored(store):
    m = await store.create(
        MemoryCreate(content="session test", agent_id="a1", session_id="sess-123")
    )
    fetched = await store.get_by_id(m.id)
    assert fetched is not None
    assert fetched.session_id == "sess-123"


async def test_memory_type_preference(store):
    m = await store.create(
        MemoryCreate(content="pref", agent_id="a1", memory_type=MemoryType.PREFERENCE)
    )
    fetched = await store.get_by_id(m.id)
    assert fetched is not None
    assert fetched.memory_type == MemoryType.PREFERENCE
