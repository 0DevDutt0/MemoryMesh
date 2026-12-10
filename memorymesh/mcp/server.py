"""
MCP stdio server for MemoryMesh.

IMPORTANT: Never write to stdout — the JSON-RPC transport uses stdout exclusively.
All logging must go to stderr (handled by memorymesh.core.logging).
Run with: python -m memorymesh.mcp.server
"""

from __future__ import annotations

import asyncio
import json

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from memorymesh.core.config import settings
from memorymesh.core.logging import get_logger, setup_logging

logger = get_logger(__name__)

_store = None
_retriever = None
_compressor = None

server = Server("memorymesh")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="store_memory",
            description=(
                "Store a new memory for an AI agent. "
                "Memory types: episodic (events), semantic (facts), "
                "procedural (skills), preference (patterns)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "The memory content to store"},
                    "agent_id": {"type": "string", "description": "Identifier for the agent"},
                    "session_id": {"type": "string", "description": "Optional session context"},
                    "memory_type": {
                        "type": "string",
                        "enum": ["episodic", "semantic", "procedural", "preference"],
                        "description": "Type of memory",
                    },
                    "importance": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Importance score (0=low, 1=high)",
                    },
                    "metadata": {
                        "type": "object",
                        "description": "Optional key-value metadata",
                    },
                },
                "required": ["content", "agent_id"],
            },
        ),
        Tool(
            name="retrieve_memories",
            description=(
                "Search with semantic similarity, retention and importance. "
                "Compressed results contain a summary. Use get_memory_source for the original."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "include_source": {
                        "type": "boolean",
                        "default": False,
                        "description": "Include the original content for compressed search results",
                    },
                    "agent_id": {
                        "type": "string",
                        "description": "Agent whose memories to search (omit to search all)",
                    },
                    "session_id": {
                        "type": "string",
                        "description": "Match this session, including episodes superseded by synthesis",
                    },
                    "read_only": {
                        "type": "boolean",
                        "default": False,
                        "description": "Search without recording accesses or refreshing retention",
                    },
                    "k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "description": "Number of results to return",
                    },
                    "min_score": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Minimum relevance score threshold",
                    },
                    "memory_type": {
                        "type": "string",
                        "enum": ["episodic", "semantic", "procedural", "preference"],
                        "description": "Filter by memory type",
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="get_memory_source",
            description="Fetch the original content and provenance for a memory ID.",
            inputSchema={
                "type": "object",
                "properties": {"memory_id": {"type": "string", "description": "Memory ID"}},
                "required": ["memory_id"],
            },
        ),
        Tool(
            name="delete_memory",
            description="Permanently delete a memory by its ID.",
            inputSchema={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "UUID of the memory to delete"},
                },
                "required": ["memory_id"],
            },
        ),
        Tool(
            name="update_memory",
            description="Update the content, importance, or metadata of an existing memory.",
            inputSchema={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "UUID of the memory to update"},
                    "content": {"type": "string", "description": "New content"},
                    "importance": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "New importance score",
                    },
                    "metadata": {"type": "object", "description": "New metadata"},
                },
                "required": ["memory_id"],
            },
        ),
        Tool(
            name="list_memories",
            description="List all memories for an agent, optionally filtered by type.",
            inputSchema={
                "type": "object",
                "properties": {
                    "agent_id": {"type": "string", "description": "Agent whose memories to list"},
                    "memory_type": {
                        "type": "string",
                        "enum": ["episodic", "semantic", "procedural", "preference"],
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                },
                "required": ["agent_id"],
            },
        ),
        Tool(
            name="get_memory_stats",
            description="Get compact statistics about stored memories.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="compress_agent_memories",
            description=(
                "Trigger tier-2 cluster compression for an agent: "
                "merges multiple episodic memories into a single semantic memory."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "agent_id": {
                        "type": "string",
                        "description": "Agent whose memories to compress",
                    },
                },
                "required": ["agent_id"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    global _store, _retriever, _compressor

    try:
        if name == "store_memory":
            from memorymesh.memory.types import MemoryType
            from memorymesh.schemas.memory import MemoryCreate

            mt_raw = arguments.get("memory_type", "episodic")
            memory = await _store.create(
                MemoryCreate(
                    content=arguments["content"],
                    agent_id=arguments["agent_id"],
                    session_id=arguments.get("session_id"),
                    memory_type=MemoryType(mt_raw),
                    importance=float(arguments.get("importance", 0.5)),
                    metadata=arguments.get("metadata", {}),
                )
            )
            payload = {"id": memory.id, "status": "stored", "type": memory.memory_type}

        elif name == "retrieve_memories":
            from memorymesh.memory.types import MemoryType
            from memorymesh.schemas.retrieval import SearchRequest

            mt_raw = arguments.get("memory_type")
            results = await _retriever.search(
                SearchRequest(
                    query=arguments["query"],
                    agent_id=arguments.get("agent_id"),
                    session_id=arguments.get("session_id"),
                    read_only=arguments.get("read_only", False),
                    k=int(arguments.get("k", 10)),
                    min_score=float(arguments.get("min_score", 0.0)),
                    memory_type=MemoryType(mt_raw) if mt_raw else None,
                    include_source=arguments.get("include_source", False),
                )
            )
            payload = [
                {
                    "id": r.memory.id,
                    "content": r.memory.content,
                    "type": r.memory.memory_type,
                    "score": r.score,
                    "rank": r.rank,
                    "importance": r.memory.importance,
                    "is_compressed": r.memory.is_compressed,
                    "summary": r.memory.summary,
                }
                for r in results
            ]

        elif name == "get_memory_source":
            memory = await _store.get_by_id(arguments["memory_id"])
            payload = memory.model_dump(mode="json") if memory else {"error": "Memory not found"}

        elif name == "delete_memory":
            deleted = await _store.delete(arguments["memory_id"])
            payload = {"deleted": deleted, "memory_id": arguments["memory_id"]}

        elif name == "update_memory":
            from memorymesh.schemas.memory import MemoryUpdate

            memory = await _store.update(
                arguments["memory_id"],
                MemoryUpdate(
                    content=arguments.get("content"),
                    importance=arguments.get("importance"),
                    metadata=arguments.get("metadata"),
                ),
            )
            if memory is None:
                payload = {"error": f"Memory {arguments['memory_id']} not found"}
            else:
                payload = {"id": memory.id, "status": "updated"}

        elif name == "list_memories":
            from memorymesh.memory.types import MemoryType

            mt_raw = arguments.get("memory_type")
            memories = await _store.list_by_agent(
                agent_id=arguments["agent_id"],
                memory_type=MemoryType(mt_raw) if mt_raw else None,
                limit=int(arguments.get("limit", 50)),
                offset=int(arguments.get("offset", 0)),
            )
            payload = [
                {
                    "id": m.id,
                    "content": (m.summary or m.content)[:200] if m.superseded_by is None else None,
                    "superseded_by": m.superseded_by,
                    "type": m.memory_type,
                    "importance": m.importance,
                    "access_count": m.access_count,
                    "decay_score": m.decay_score,
                    "is_compressed": m.is_compressed,
                }
                for m in memories
            ]

        elif name == "get_memory_stats":
            payload = await _store.get_stats()

        elif name == "compress_agent_memories":
            new_id = await _compressor.compress_cluster(arguments["agent_id"])
            payload = {
                "agent_id": arguments["agent_id"],
                "new_semantic_memory_id": new_id,
                "status": "compressed" if new_id else "skipped (not enough memories)",
            }

        else:
            payload = {"error": f"Unknown tool: {name}"}

    except Exception as exc:
        logger.error("Tool call failed", extra={"tool": name}, exc_info=True)
        payload = {"error": str(exc), "tool": name}

    return [TextContent(type="text", text=json.dumps(payload, default=str))]


async def _main() -> None:
    global _store, _retriever, _compressor

    setup_logging()
    logger.info("MemoryMesh MCP server starting")

    from memorymesh.core.database import Database
    from memorymesh.memory.compressor import Compressor
    from memorymesh.memory.embedder import Embedder
    from memorymesh.memory.retriever import Retriever
    from memorymesh.memory.store import MemoryStore

    db = Database()
    await db.connect()

    try:
        embedder = Embedder()
        await asyncio.to_thread(embedder.load)
        await db.verify_embedding_model(
            embedder.model_name, embedder.dimension, adopt_legacy=settings.adopt_legacy_embeddings
        )

        _store = MemoryStore(db, embedder)
        _retriever = Retriever(_store, embedder)
        _compressor = Compressor(_store)

        logger.info("MemoryMesh MCP server ready and listening on stdio")
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )
    finally:
        await db.close()
        logger.info("MemoryMesh MCP server stopped")


def run_mcp() -> None:
    asyncio.run(_main())


if __name__ == "__main__":
    run_mcp()
