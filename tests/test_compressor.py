from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock, patch

import pytest

from memorymesh.core.config import settings
from memorymesh.core.database import Database
from memorymesh.memory.compressor import Compressor
from memorymesh.memory.store import MemoryStore, utc_now
from memorymesh.memory.types import MemoryType
from memorymesh.schemas.memory import MemoryCreate, MemoryUpdate
from memorymesh.schemas.retrieval import SearchRequest


async def test_compress_single_basic(store, compressor, mock_groq_response):
    m = await store.create(
        MemoryCreate(
            content="Very detailed episodic memory about the user asking about Python async patterns",
            agent_id="comp-agent-1",
            importance=0.7,
        )
    )

    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_groq_response

    with patch.object(compressor, "_get_groq", return_value=mock_client):
        summary = await compressor.compress_single(m.id)

    assert summary == "Compressed: user prefers concise responses and dark mode."
    updated = await store.get_by_id(m.id)
    assert updated is not None
    assert updated.is_compressed is True
    assert updated.summary == summary


async def test_compress_single_already_compressed_is_noop(store, compressor):
    m = await store.create(MemoryCreate(content="already compressed", agent_id="a1"))
    await store._db.execute(
        "UPDATE memories SET is_compressed = 1, summary = 'prior summary' WHERE id = ?",
        (m.id,),
    )
    await store._db.commit()

    result = await compressor.compress_single(m.id)
    assert result is None


async def test_compress_single_missing_memory_returns_none(store, compressor):
    result = await compressor.compress_single("00000000-0000-0000-0000-000000000000")
    assert result is None


async def test_compress_single_logs_to_compression_log(store, compressor, mock_groq_response):
    original = "A detailed loggable memory about how the user prefers to communicate and what themes they use."
    m = await store.create(MemoryCreate(content=original, agent_id="log-agent"))
    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_groq_response

    with patch.object(compressor, "_get_groq", return_value=mock_client):
        await compressor.compress_single(m.id)

    log = await store.get_compression_log(10)
    assert any(entry["memory_id"] == m.id for entry in log)
    entry = next(e for e in log if e["memory_id"] == m.id)
    assert entry["original_content"] == original


async def test_compress_cluster_requires_minimum_3(store, compressor):
    for i in range(2):
        await store.create(
            MemoryCreate(content=f"ep {i}", agent_id="low-agent", memory_type=MemoryType.EPISODIC)
        )
    result = await compressor.compress_cluster("low-agent")
    assert result is None


async def test_compress_cluster_creates_semantic_memory(store, compressor, mock_mistral_response):
    agent_id = "cluster-agent"
    for i in range(5):
        await store.create(
            MemoryCreate(
                content=f"Episodic event number {i} in the agent session",
                agent_id=agent_id,
                memory_type=MemoryType.EPISODIC,
            )
        )

    mock_client = AsyncMock()
    mock_client.chat.complete_async.return_value = mock_mistral_response

    with patch.object(compressor, "_get_mistral", return_value=mock_client):
        new_id = await compressor.compress_cluster(agent_id)

    assert new_id is not None
    new_memory = await store.get_by_id(new_id)
    assert new_memory is not None
    assert new_memory.memory_type == MemoryType.SEMANTIC
    assert new_memory.content == "Synthesized semantic memory covering multiple user events."
    assert new_memory.importance == pytest.approx(0.8)
    assert "compressed_from" in new_memory.metadata


async def test_compress_cluster_marks_sources_compressed(store, compressor, mock_mistral_response):
    agent_id = "mark-agent"
    source_ids = []
    for i in range(4):
        m = await store.create(
            MemoryCreate(
                content=f"source memory {i}",
                agent_id=agent_id,
                memory_type=MemoryType.EPISODIC,
            )
        )
        source_ids.append(m.id)

    mock_client = AsyncMock()
    mock_client.chat.complete_async.return_value = mock_mistral_response

    with patch.object(compressor, "_get_mistral", return_value=mock_client):
        await compressor.compress_cluster(agent_id)

    for mid in source_ids:
        m = await store.get_by_id(mid)
        assert m is not None
        assert m.is_compressed is True


async def test_run_auto_compression_returns_stats(store, compressor, mock_groq_response):
    import datetime

    agent_id = "auto-agent"
    await store.create(MemoryCreate(content="old memory to compress", agent_id=agent_id))
    old_date = (
        datetime.datetime.now(datetime.UTC).replace(tzinfo=None) - datetime.timedelta(days=10)
    ).isoformat()
    await store._db.execute(
        "UPDATE memories SET created_at = ? WHERE agent_id = ?", (old_date, agent_id)
    )
    await store._db.commit()

    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_groq_response

    with patch.object(compressor, "_get_groq", return_value=mock_client):
        stats = await compressor.run_auto_compression()

    assert "tier1_compressed" in stats
    assert "tier1_errors" in stats
    assert "tier2_merged" in stats
    assert isinstance(stats["tier1_compressed"], int)


async def test_tier1_summary_in_search_and_invalidated_by_content_edit(
    store, retriever, compressor, mock_groq_response
):
    original = (
        "Synthetic source text about the user preferring brief responses and a dark interface."
    )
    memory = await store.create(MemoryCreate(content=original, agent_id="tier1"))
    client = AsyncMock()
    client.chat.completions.create.return_value = mock_groq_response
    with patch.object(compressor, "_get_groq", return_value=client):
        summary = await compressor.compress_single(memory.id)
    assert summary
    query = SearchRequest(query="format preference", agent_id="tier1")
    (compact,) = await retriever.search(query)
    assert compact.memory.content == summary
    assert compact.memory.summary is None
    (with_source,) = await retriever.search(query.model_copy(update={"include_source": True}))
    assert with_source.memory.content == original
    assert with_source.memory.summary == summary
    updated = await store.update(memory.id, MemoryUpdate(content="An updated preference."))
    assert updated is not None and not updated.is_compressed and updated.summary is None


async def test_tier1_rejects_nonshrinking_summary(store, compressor, mock_groq_response):
    memory = await store.create(MemoryCreate(content="Short.", agent_id="short"))
    client = AsyncMock()
    client.chat.completions.create.return_value = mock_groq_response
    with patch.object(compressor, "_get_groq", return_value=client):
        assert await compressor.compress_single(memory.id) is None
    assert await store.get_compression_log() == []


async def test_age_based_pass_merges_tier1_sources(
    store, compressor, retriever, mock_groq_response, mock_mistral_response, monkeypatch
):
    agent = "old"
    source_ids = []
    for i in range(3):
        original = (
            f"Synthetic event {i} about the user preferring brief responses and a dark interface."
        )
        remembered = await store.create(
            MemoryCreate(content=original, agent_id=agent, session_id=f"session-{i % 2}")
        )
        source_ids.append(remembered.id)
    async with store._db.transaction() as conn:
        await conn.execute(
            "UPDATE memories SET created_at = '2000-01-01', last_accessed = '2000-01-01' "
            "WHERE agent_id = ?",
            (agent,),
        )
    groq = AsyncMock()
    groq.chat.completions.create.return_value = mock_groq_response
    mistral = AsyncMock()
    mistral.chat.complete_async.return_value = mock_mistral_response
    monkeypatch.setattr(settings, "groq_api_key", "stub")
    monkeypatch.setattr(settings, "mistral_api_key", "stub")
    with (
        patch.object(compressor, "_get_groq", return_value=groq),
        patch.object(compressor, "_get_mistral", return_value=mistral),
    ):
        stats = await compressor.run_auto_compression()
    assert stats == {"tier1_compressed": 3, "tier1_errors": 0, "tier2_merged": 1, "tier2_errors": 0}
    (summary,) = await retriever.search(
        SearchRequest(query="the user's preferences", agent_id=agent)
    )
    assert set(summary.memory.metadata["compressed_from"]) == set(source_ids)
    session_results = await retriever.search(
        SearchRequest(
            query="the user's preferences", agent_id=agent, session_id="session-1", read_only=True
        )
    )
    assert [hit.memory.id for hit in session_results] == [source_ids[1]]
    source = await store.get_by_id(source_ids[0])
    assert source is not None and source.superseded_by == summary.memory.id
    assert len(await store.get_compression_log()) == 6

    edited = await store.update(source.id, MemoryUpdate(content="New event for the user."))
    assert edited is not None and edited.superseded_by is None and not edited.is_compressed
    assert await store.get_by_id(summary.memory.id) is None
    sibling = await store.get_by_id(source_ids[1])
    assert sibling is not None and sibling.superseded_by is None and sibling.is_compressed


async def test_overlapping_merges_use_one_summary_across_connections(
    db_file, mock_embedder, mock_mistral_response
):
    first = Database(str(db_file))
    second = Database(str(db_file))
    await first.connect()
    await second.connect()
    try:
        store = MemoryStore(first, mock_embedder)
        for i in range(3):
            await store.create(
                MemoryCreate(content=f"Synthetic memory number {i}", agent_id="shared")
            )
        both_started = asyncio.Event()
        call_count = 0

        async def synthesize(**_):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), 5)
            return mock_mistral_response

        client = AsyncMock()
        client.chat.complete_async.side_effect = synthesize
        with patch.object(Compressor, "_get_mistral", return_value=client):
            one, two = await asyncio.gather(
                Compressor(store).compress_cluster("shared"),
                Compressor(MemoryStore(second, mock_embedder)).compress_cluster("shared"),
            )
        assert one and one == two
        assert len(await store.list_by_agent("shared", MemoryType.SEMANTIC)) == 1
        assert len(await store.get_compression_log()) == 3
    finally:
        await second.close()
        await first.close()


async def test_tier2_rolls_back_if_the_audit_write_fails(store, compressor, mock_mistral_response):
    for i in range(3):
        await store.create(MemoryCreate(content=f"Synthetic event {i}", agent_id="rollback"))
    async with store._db.transaction() as conn:
        await conn.execute(
            """CREATE TRIGGER fail_audit BEFORE INSERT ON compression_log
               BEGIN SELECT RAISE(ABORT, 'audit failed'); END"""
        )
    client = AsyncMock()
    client.chat.complete_async.return_value = mock_mistral_response
    with patch.object(compressor, "_get_mistral", return_value=client):
        with pytest.raises(sqlite3.IntegrityError, match="audit failed"):
            await compressor.compress_cluster("rollback")
    memories = await store.list_by_agent("rollback")
    assert len(memories) == 3 and all(not m.is_compressed for m in memories)
    assert await store.get_compression_log() == []


async def test_migration_preserves_legacy_summary_and_synthesis_link(db_file, mock_embedder):
    original_id = "11111111-1111-1111-1111-111111111111"
    synthesis_id = "22222222-2222-2222-2222-222222222222"
    other_id = "33333333-3333-3333-3333-333333333333"
    when = utc_now().isoformat()
    with closing(sqlite3.connect(db_file)) as legacy, legacy:
        legacy.execute(
            """CREATE TABLE memories (
                 id TEXT PRIMARY KEY, agent_id TEXT NOT NULL, session_id TEXT, memory_type TEXT,
                 content TEXT, summary TEXT, importance REAL DEFAULT 0.5,
                 access_count INTEGER DEFAULT 0, last_accessed TEXT, created_at TEXT,
                 metadata TEXT DEFAULT '{}', is_compressed INTEGER DEFAULT 0,
                 decay_score REAL DEFAULT 1.0
               )"""
        )
        legacy.executemany(
            """INSERT INTO memories (id, agent_id, memory_type, content, summary, is_compressed,
                                     created_at, last_accessed)
               VALUES (?, 'legacy', ?, ?, ?, ?, ?, ?)""",
            [
                (
                    original_id,
                    "episodic",
                    "Original",
                    f"Synthesized into {synthesis_id}",
                    1,
                    when,
                    when,
                ),
                (synthesis_id, "semantic", "Synthesis", None, 0, when, when),
                (other_id, "episodic", "Other original", "Other summary", 1, when, when),
            ],
        )
    db = Database(str(db_file))
    await db.connect()
    try:
        store = MemoryStore(db, mock_embedder)
        original = await store.get_by_id(original_id)
        assert original and original.superseded_by == synthesis_id and original.summary is None
        other = await store.get_by_id(other_id)
        assert other and other.summary == "Other summary" and other.is_compressed
        assert await store.delete(synthesis_id)
        restored = await store.get_by_id(original_id)
        assert restored and restored.superseded_by is None and not restored.is_compressed
    finally:
        await db.close()
