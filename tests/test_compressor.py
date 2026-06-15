from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from memorymesh.memory.types import MemoryType
from memorymesh.schemas.memory import MemoryCreate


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
    m = await store.create(
        MemoryCreate(content="loggable memory content", agent_id="log-agent")
    )
    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_groq_response

    with patch.object(compressor, "_get_groq", return_value=mock_client):
        await compressor.compress_single(m.id)

    log = await store.get_compression_log(10)
    assert any(entry["memory_id"] == m.id for entry in log)
    entry = next(e for e in log if e["memory_id"] == m.id)
    assert entry["original_content"] == "loggable memory content"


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
    await store.create(
        MemoryCreate(content="old memory to compress", agent_id=agent_id)
    )
    old_date = (datetime.datetime.utcnow() - datetime.timedelta(days=10)).isoformat()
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
