from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from memorymesh.api.main import app
from memorymesh.core.config import settings
from memorymesh.core.database import Database
from memorymesh.core.logging import _JSONFormatter
from memorymesh.mcp import server as mcp_server
from memorymesh.memory.compressor import Compressor
from memorymesh.memory.retriever import Retriever
from memorymesh.memory.store import MemoryStore


async def test_rest_and_mcp_share_persisted_compact_context(
    db_file, mock_embedder, mock_groq_response, monkeypatch
):
    original = (
        "The user prefers responses in a concise style and dark mode on all of their devices."
    )
    route = "/v1/memories/"
    monkeypatch.setattr(settings, "db_path", str(db_file))
    client = AsyncMock()
    client.chat.completions.create.return_value = mock_groq_response
    with patch("memorymesh.api.main.Embedder", return_value=mock_embedder):
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://memorymesh"
            ) as api,
        ):
            created = await api.post(route, json={"agent_id": "transport", "content": original})
            assert created.status_code == 201
            memory_id = created.json()["id"]
            compress_route = f"/v1/compress/memory/{memory_id}/tier1"
            monkeypatch.setattr(settings, "groq_api_key", "")
            assert (await api.post(compress_route)).status_code == 503
            with patch.object(Compressor, "_get_groq", return_value=client):
                compressed = await api.post(compress_route)
            assert compressed.status_code == 200
            summary = compressed.json()["summary"]

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://memorymesh"
            ) as api,
        ):
            results = await api.post(
                f"{route}search", json={"agent_id": "transport", "query": "answer style"}
            )
            assert results.status_code == 200
            result = results.json()[0]["memory"]
            assert result["id"] == memory_id
            assert result["content"] == summary
            assert result["summary"] is None
            assert (await api.get(route + memory_id)).json()["content"] == original

    db = Database(str(db_file))
    await db.connect()
    try:
        store = MemoryStore(db, mock_embedder)
        with patch.multiple(mcp_server, _store=store, _retriever=Retriever(store, mock_embedder)):
            async with create_connected_server_and_client_session(mcp_server.server) as session:
                assert "get_memory_source" in {
                    tool.name for tool in (await session.list_tools()).tools
                }
                mcp_results = await session.call_tool(
                    "retrieve_memories", {"agent_id": "transport", "query": "answer style"}
                )
                mcp_source = await session.call_tool("get_memory_source", {"memory_id": memory_id})
                assert not mcp_results.isError and not mcp_source.isError
                assert json.loads(mcp_results.content[0].text)[0]["content"] == summary
                assert json.loads(mcp_source.content[0].text)["content"] == original
    finally:
        await db.close()


async def test_rest_batch_rolls_back_and_can_be_retried(db_file, mock_embedder, monkeypatch):
    monkeypatch.setattr(settings, "db_path", str(db_file))
    body = {
        "memories": [
            {"agent_id": "batch-a", "content": "keep this memory", "metadata": {"order": 1}},
            {"agent_id": "batch-b", "content": "reject this memory", "memory_type": "semantic"},
        ]
    }
    with patch("memorymesh.api.main.Embedder", return_value=mock_embedder):
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://memorymesh",
            ) as api,
        ):
            db = app.state.db
            async with db.transaction() as conn:
                await conn.execute(
                    """CREATE TRIGGER reject_second_memory BEFORE INSERT ON memories
                       WHEN NEW.content = 'reject this memory'
                       BEGIN SELECT RAISE(ABORT, 'test batch failure'); END"""
                )

            failed = await api.post("/v1/memories/batch", json=body)
            assert failed.status_code == 500
            assert await db.fetchall("SELECT id FROM memories") == []
            assert await db.fetchall("SELECT memory_id FROM embeddings") == []

            async with db.transaction() as conn:
                await conn.execute("DROP TRIGGER reject_second_memory")

            mock_embedder.encode.reset_mock()
            created = await api.post("/v1/memories/batch", json=body)
            assert created.status_code == 201
            mock_embedder.encode.assert_called_once_with(["keep this memory", "reject this memory"])
            memories = created.json()
            assert [memory["agent_id"] for memory in memories] == ["batch-a", "batch-b"]
            assert memories[0]["metadata"] == {"order": 1}
            assert memories[1]["memory_type"] == "semantic"
            for memory in memories:
                saved = await api.get(f"/v1/memories/{memory['id']}")
                assert saved.json() == memory
            assert {
                row["memory_id"] for row in await db.fetchall("SELECT memory_id FROM embeddings")
            } == {memory["id"] for memory in memories}


async def test_rest_and_mcp_refuse_different_embedding_model(db_file, mock_embedder, monkeypatch):
    monkeypatch.setattr(settings, "db_path", str(db_file))
    with patch("memorymesh.api.main.Embedder", return_value=mock_embedder):
        async with app.router.lifespan_context(app):
            pass
        mock_embedder.model_name = "different-model-with-same-dimension"
        with pytest.raises(RuntimeError, match="Database uses embedding model 'memorymesh-test'"):
            async with app.router.lifespan_context(app):
                pytest.fail("REST started with a different model")

    with (
        patch("memorymesh.memory.embedder.Embedder", return_value=mock_embedder),
        patch.object(mcp_server, "stdio_server") as stdio,
        pytest.raises(RuntimeError, match="Database uses embedding model 'memorymesh-test'"),
    ):
        await mcp_server._main()
    stdio.assert_not_called()


async def test_rest_and_mcp_support_read_only_session_recall(mock_embedder, monkeypatch):
    monkeypatch.setattr(settings, "db_path", ":memory:")
    body = {
        "memories": [
            {"agent_id": "a", "session_id": "chat-1", "content": "match"},
            {"agent_id": "a", "session_id": "chat-2", "content": "other session"},
            {"agent_id": "a", "content": "no session"},
            {"agent_id": "b", "session_id": "chat-1", "content": "other agent"},
        ]
    }
    route = "/v1/memories/"
    search = {"agent_id": "a", "session_id": "chat-1", "query": "match"}
    with patch("memorymesh.api.main.Embedder", return_value=mock_embedder):
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://memorymesh"
            ) as api,
        ):
            created = await api.post(f"{route}batch", json=body)
            assert created.status_code == 201
            memory_id = created.json()[0]["id"]
            db = app.state.db
            async with db.transaction() as conn:
                await conn.execute(
                    "UPDATE memories SET last_accessed = '2000-01-01', decay_score = 0.25 "
                    "WHERE id = ?",
                    (memory_id,),
                )
            before = (await api.get(route + memory_id)).json()

            results = await api.post(f"{route}search", json={**search, "read_only": True})
            assert results.status_code == 200
            assert [hit["memory"]["id"] for hit in results.json()] == [memory_id]
            with patch.multiple(mcp_server, _store=app.state.store, _retriever=app.state.retriever):
                async with create_connected_server_and_client_session(mcp_server.server) as session:
                    results = await session.call_tool(
                        "retrieve_memories", {**search, "read_only": True}
                    )
                    assert not results.isError
                    assert [hit["id"] for hit in json.loads(results.content[0].text)] == [memory_id]

            assert (await api.get(route + memory_id)).json() == before
            assert await db.fetchall("SELECT * FROM access_log") == []

            results = await api.post(f"{route}search", json=search)
            assert results.status_code == 200
            after = (await api.get(route + memory_id)).json()
            assert after["access_count"] == before["access_count"] + 1
            assert after["last_accessed"] > before["last_accessed"]
            assert after["decay_score"] == 1.0
            (access,) = await db.fetchall("SELECT memory_id, query_used FROM access_log")
            assert tuple(access) == (memory_id, "match")


def test_json_formatter_handles_timestamps_and_exception_logging():
    try:
        raise ValueError("synthetic")
    except ValueError:
        record = logging.LogRecord("test", logging.ERROR, __file__, 1, "error", (), sys.exc_info())
    record.agent = "demo"
    output = json.loads(_JSONFormatter().format(record))
    assert datetime.fromisoformat(output["ts"]).utcoffset().total_seconds() == 0
    assert "ValueError: synthetic" in output["exc"]
    assert output["agent"] == "demo" and "exc_info" not in output
