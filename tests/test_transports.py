from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from unittest.mock import AsyncMock, patch

import httpx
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
