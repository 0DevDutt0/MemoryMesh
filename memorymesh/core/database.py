from __future__ import annotations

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
    decay_score REAL NOT NULL DEFAULT 1.0
)
"""

_CREATE_EMBEDDINGS = """
CREATE TABLE IF NOT EXISTS embeddings (
    memory_id TEXT PRIMARY KEY,
    vector BLOB NOT NULL,
    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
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
    "CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type)",
    "CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_access_log_memory ON access_log(memory_id)",
]


class Database:
    def __init__(self, db_path: str | None = None) -> None:
        from memorymesh.core.config import settings

        self._path = db_path if db_path is not None else settings.db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self._conn = await aiosqlite.connect(self._path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL")
        await self._conn.execute("PRAGMA foreign_keys=ON")
        await self._conn.execute("PRAGMA synchronous=NORMAL")
        await self._apply_ddl()
        logger.info("Database connected", extra={"path": self._path})

    async def _apply_ddl(self) -> None:
        for stmt in [_CREATE_MEMORIES, _CREATE_EMBEDDINGS, _CREATE_COMPRESSION_LOG, _CREATE_ACCESS_LOG]:
            await self._conn.execute(stmt)  # type: ignore[union-attr]
        for idx in _INDICES:
            await self._conn.execute(idx)  # type: ignore[union-attr]
        await self._conn.commit()  # type: ignore[union-attr]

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
        return await self.conn.execute(sql, params)

    async def executemany(self, sql: str, params_list: list[tuple]) -> None:
        await self.conn.executemany(sql, params_list)

    async def fetchall(self, sql: str, params: tuple = ()) -> list[aiosqlite.Row]:
        async with self.conn.execute(sql, params) as cur:
            return await cur.fetchall()

    async def fetchone(self, sql: str, params: tuple = ()) -> aiosqlite.Row | None:
        async with self.conn.execute(sql, params) as cur:
            return await cur.fetchone()

    async def commit(self) -> None:
        await self.conn.commit()
