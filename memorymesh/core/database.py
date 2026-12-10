from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import aiosqlite

from memorymesh.core.logging import get_logger

logger = get_logger(__name__)

_CREATE_MEMORIES = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    session_id TEXT,
    memory_type TEXT NOT NULL DEFAULT 'episodic',
    content TEXT NOT NULL,
    summary TEXT,
    importance REAL NOT NULL DEFAULT 0.5,
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed TEXT NOT NULL,
    created_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    is_compressed INTEGER NOT NULL DEFAULT 0,
    decay_score REAL NOT NULL DEFAULT 1.0,
    content_revision INTEGER NOT NULL DEFAULT 0,
    superseded_by TEXT REFERENCES memories(id) ON DELETE SET NULL
)
"""

_CREATE_EMBEDDINGS = """
CREATE TABLE IF NOT EXISTS embeddings (
    memory_id TEXT PRIMARY KEY,
    vector BLOB NOT NULL,
    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
)
"""

_CREATE_EMBEDDING_MODEL = """
CREATE TABLE IF NOT EXISTS embedding_model (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    model_name TEXT NOT NULL,
    dimension INTEGER NOT NULL CHECK (dimension > 0)
)
"""

_CREATE_COMPRESSION_LOG = """
CREATE TABLE IF NOT EXISTS compression_log (
    id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL,
    original_content TEXT NOT NULL,
    compressed_at TEXT NOT NULL,
    model_used TEXT NOT NULL
)
"""

_CREATE_ACCESS_LOG = """
CREATE TABLE IF NOT EXISTS access_log (
    id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL,
    accessed_at TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    query_used TEXT
)
"""

_INDICES = [
    "CREATE INDEX IF NOT EXISTS idx_memories_agent ON memories(agent_id)",
    "CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id, agent_id) "
    "WHERE session_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type)",
    "CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_access_log_memory ON access_log(memory_id)",
    "CREATE INDEX IF NOT EXISTS idx_compression_log_memory ON compression_log(memory_id)",
    "CREATE INDEX IF NOT EXISTS idx_memories_superseded ON memories(superseded_by)",
]


class Database:
    def __init__(self, db_path: str | None = None) -> None:
        from memorymesh.core.config import settings

        self._path = db_path if db_path is not None else settings.db_path
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        self._conn = await aiosqlite.connect(self._path)
        try:
            self.conn.row_factory = aiosqlite.Row
            await self.conn.execute("PRAGMA journal_mode=WAL")
            await self.conn.execute("PRAGMA foreign_keys=ON")
            await self.conn.execute("PRAGMA synchronous=NORMAL")
            await self._apply_ddl()
        except BaseException:
            await self.close()
            raise
        logger.info("Database connected", extra={"path": self._path})

    async def _apply_ddl(self) -> None:
        async with self.transaction() as conn:
            for stmt in (
                _CREATE_MEMORIES,
                _CREATE_EMBEDDINGS,
                _CREATE_EMBEDDING_MODEL,
                _CREATE_COMPRESSION_LOG,
                _CREATE_ACCESS_LOG,
            ):
                await conn.execute(stmt)
            async with conn.execute("PRAGMA table_info(memories)") as cursor:
                columns = {row["name"] for row in await cursor.fetchall()}
            if "content_revision" not in columns:
                await conn.execute(
                    "ALTER TABLE memories ADD COLUMN content_revision INTEGER NOT NULL DEFAULT 0"
                )
            if "superseded_by" not in columns:
                await conn.execute(
                    "ALTER TABLE memories ADD COLUMN superseded_by TEXT "
                    "REFERENCES memories(id) ON DELETE SET NULL"
                )
                # Earlier versions stored the Tier 2 target in a summary status message.
                await conn.execute(
                    """UPDATE memories
                       SET superseded_by = (SELECT id FROM memories AS target
                               WHERE target.id = substr(memories.summary, 18)
                               AND target.agent_id = memories.agent_id AND target.id != memories.id),
                           summary = NULL,
                           is_compressed = EXISTS (
                               SELECT 1 FROM memories AS target
                               WHERE target.id = substr(memories.summary, 18)
                               AND target.agent_id = memories.agent_id AND target.id != memories.id)
                       WHERE memory_type = 'episodic' AND is_compressed = 1
                         AND summary LIKE 'Synthesized into %' AND length(summary) = 53"""
                )
            for stmt in _INDICES:
                await conn.execute(stmt)

    async def verify_embedding_model(
        self, model_name: str, dimension: int, *, adopt_legacy: bool = False
    ) -> None:
        # Serialize the first registration across REST and MCP before either can serve requests.
        async with self.transaction() as conn:
            async with conn.execute(
                "SELECT model_name, dimension FROM embedding_model WHERE id = 1"
            ) as cursor:
                stored = await cursor.fetchone()
            if stored is not None:
                if (stored["model_name"], stored["dimension"]) != (model_name, dimension):
                    raise RuntimeError(
                        f"Database uses embedding model {stored['model_name']!r} "
                        f"({stored['dimension']} dimensions), but the loaded model is "
                        f"{model_name!r} ({dimension} dimensions). Use the original model or "
                        "set DB_PATH to a new database."
                    )
                return

            async with conn.execute(
                "SELECT MIN(length(vector)), MAX(length(vector)) FROM embeddings"
            ) as cursor:
                min_size, max_size = await cursor.fetchone()
            if min_size is not None:
                # Embeddings are stored as float32, so each component occupies four bytes.
                if min_size != dimension * 4 or max_size != dimension * 4:
                    raise RuntimeError(
                        f"Legacy database contains embeddings incompatible with the "
                        f"{dimension}-dimensional model {model_name!r}. "
                        "Use the original model or set DB_PATH to a new database."
                    )
                if not adopt_legacy:
                    raise RuntimeError(
                        "Legacy database has no recorded embedding model. Confirm that "
                        f"{model_name!r} generated the existing embeddings, then start once "
                        "with ADOPT_LEGACY_EMBEDDINGS=true."
                    )

            await conn.execute(
                "INSERT INTO embedding_model (id, model_name, dimension) VALUES (1, ?, ?)",
                (model_name, dimension),
            )

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database not connected — call connect() first")
        return self._conn

    async def execute(self, sql: str, params: tuple = ()) -> aiosqlite.Cursor:
        async with self._lock:
            return await self.conn.execute(sql, params)

    async def executemany(self, sql: str, params_list: list[tuple]) -> None:
        async with self._lock:
            await self.conn.executemany(sql, params_list)

    async def fetchall(self, sql: str, params: tuple = ()) -> list[aiosqlite.Row]:
        async with self._lock, self.conn.execute(sql, params) as cur:
            return await cur.fetchall()

    async def fetchone(self, sql: str, params: tuple = ()) -> aiosqlite.Row | None:
        async with self._lock, self.conn.execute(sql, params) as cur:
            return await cur.fetchone()

    async def commit(self) -> None:
        async with self._lock:
            await self.conn.commit()

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        async with self._lock:
            try:
                await self.conn.execute("BEGIN IMMEDIATE")
                yield self.conn
                await self.conn.commit()
            except BaseException:
                await self.conn.rollback()
                raise
