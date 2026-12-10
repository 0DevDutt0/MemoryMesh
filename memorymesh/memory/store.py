from __future__ import annotations

import asyncio
import datetime
import json
import uuid

import aiosqlite
import numpy as np

from memorymesh.core.database import Database
from memorymesh.core.logging import get_logger
from memorymesh.memory.embedder import Embedder
from memorymesh.memory.types import MemoryType
from memorymesh.schemas.memory import MemoryCreate, MemoryResponse, MemoryUpdate

logger = get_logger(__name__)


def utc_now() -> datetime.datetime:
    # Keep the UTC format used by existing SQLite timestamps for chronological sorting.
    return datetime.datetime.now(datetime.UTC).replace(tzinfo=None)


def _row_to_response(row) -> MemoryResponse:
    d = dict(row)
    d["metadata"] = json.loads(d.get("metadata") or "{}")
    d["is_compressed"] = bool(d["is_compressed"])
    d["last_accessed"] = datetime.datetime.fromisoformat(d["last_accessed"])
    d["created_at"] = datetime.datetime.fromisoformat(d["created_at"])
    return MemoryResponse.model_validate(d)


class MemoryStore:
    def __init__(self, db: Database, embedder: Embedder) -> None:
        self._db = db
        self._embedder = embedder

    async def create(self, data: MemoryCreate) -> MemoryResponse:
        vector_blob = await self.encode_blob(data.content)
        async with self._db.transaction() as conn:
            memory_id = await self.insert_memory(conn, data, vector_blob)
        logger.info("Memory created", extra={"id": memory_id, "agent": data.agent_id})
        result = await self.get_by_id(memory_id)
        assert result is not None
        return result

    async def create_batch(self, memories: list[MemoryCreate]) -> list[MemoryResponse]:
        if not memories:
            return []

        vectors = await asyncio.to_thread(
            self._embedder.encode, [memory.content for memory in memories]
        )
        vector_blobs = [self._embedder.vector_to_bytes(vector) for vector in vectors]
        async with self._db.transaction() as conn:
            memory_ids = [
                await self.insert_memory(conn, memory, vector_blob)
                for memory, vector_blob in zip(memories, vector_blobs, strict=True)
            ]
            placeholders = ", ".join("?" for _ in memory_ids)
            async with conn.execute(
                f"SELECT * FROM memories WHERE id IN ({placeholders})", memory_ids
            ) as cursor:
                by_id = {row["id"]: _row_to_response(row) for row in await cursor.fetchall()}
            results = [by_id[memory_id] for memory_id in memory_ids]

        logger.info("Memory batch created", extra={"count": len(results)})
        return results

    async def encode_blob(self, content: str) -> bytes:
        vector = await asyncio.to_thread(self._embedder.encode, content)
        return self._embedder.vector_to_bytes(vector)

    async def insert_memory(
        self, conn: aiosqlite.Connection, data: MemoryCreate, vector_blob: bytes
    ) -> str:
        memory_id = str(uuid.uuid4())
        now = utc_now().isoformat()

        await conn.execute(
            """INSERT INTO memories
               (id, agent_id, session_id, memory_type, content, importance,
                access_count, last_accessed, created_at, metadata, is_compressed, decay_score)
               VALUES (?,?,?,?,?,?,0,?,?,?,0,1.0)""",
            (
                memory_id,
                data.agent_id,
                data.session_id,
                data.memory_type.value,
                data.content,
                data.importance,
                now,
                now,
                json.dumps(data.metadata),
            ),
        )
        await conn.execute(
            "INSERT INTO embeddings (memory_id, vector) VALUES (?,?)",
            (memory_id, vector_blob),
        )
        return memory_id

    async def get_by_id(self, memory_id: str) -> MemoryResponse | None:
        row = await self._db.fetchone("SELECT * FROM memories WHERE id = ?", (memory_id,))
        if row is None:
            return None
        return _row_to_response(row)

    async def update(self, memory_id: str, data: MemoryUpdate) -> MemoryResponse | None:
        existing = await self.get_by_id(memory_id)
        if existing is None:
            return None

        updates: list[str] = []
        params: list = []
        vector_blob = None

        if data.content is not None:
            vector_blob = await self.encode_blob(data.content)
        if data.importance is not None:
            updates.append("importance = ?")
            params.append(data.importance)
        if data.metadata is not None:
            updates.append("metadata = ?")
            params.append(json.dumps(data.metadata))

        if updates or vector_blob is not None:
            async with self._db.transaction() as conn:
                async with conn.execute(
                    "SELECT content, superseded_by FROM memories WHERE id = ?", (memory_id,)
                ) as cursor:
                    current = await cursor.fetchone()
                if current is None:
                    return None
                if vector_blob is not None and current["content"] != data.content:
                    if current["superseded_by"] is not None:
                        await self._delete_memory(conn, current["superseded_by"])
                    updates.extend(
                        (
                            "content = ?",
                            "content_revision = content_revision + 1",
                            "summary = NULL",
                            "is_compressed = 0",
                        )
                    )
                    params.append(data.content)
                    await conn.execute(
                        "INSERT INTO embeddings (memory_id, vector) VALUES (?, ?) "
                        "ON CONFLICT(memory_id) DO UPDATE SET vector = excluded.vector",
                        (memory_id, vector_blob),
                    )
                if updates:
                    await conn.execute(
                        f"UPDATE memories SET {', '.join(updates)} WHERE id = ?",
                        (*params, memory_id),
                    )
        return await self.get_by_id(memory_id)

    async def delete(self, memory_id: str) -> bool:
        async with self._db.transaction() as conn:
            async with conn.execute(
                "SELECT superseded_by FROM memories WHERE id = ?", (memory_id,)
            ) as cursor:
                current = await cursor.fetchone()
            if current is None:
                return False
            if current["superseded_by"] is not None:
                await self._delete_memory(conn, current["superseded_by"])
            await self._delete_memory(conn, memory_id)
            return True

    async def _delete_memory(self, conn: aiosqlite.Connection, memory_id: str) -> None:
        await conn.execute(
            "UPDATE memories SET is_compressed = (summary IS NOT NULL), superseded_by = NULL "
            "WHERE superseded_by = ?",
            (memory_id,),
        )
        await conn.execute("DELETE FROM compression_log WHERE memory_id = ?", (memory_id,))
        await conn.execute("DELETE FROM access_log WHERE memory_id = ?", (memory_id,))
        await conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))

    async def list_by_agent(
        self,
        agent_id: str,
        memory_type: MemoryType | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryResponse]:
        if memory_type is not None:
            rows = await self._db.fetchall(
                "SELECT * FROM memories WHERE agent_id=? AND memory_type=? "
                "ORDER BY last_accessed DESC LIMIT ? OFFSET ?",
                (agent_id, memory_type.value, limit, offset),
            )
        else:
            rows = await self._db.fetchall(
                "SELECT * FROM memories WHERE agent_id=? "
                "ORDER BY last_accessed DESC LIMIT ? OFFSET ?",
                (agent_id, limit, offset),
            )
        return [_row_to_response(r) for r in rows]

    async def record_access(self, memory_id: str, agent_id: str, query: str | None = None) -> None:
        now = utc_now().isoformat()
        async with self._db.transaction() as conn:
            cur = await conn.execute(
                "UPDATE memories SET access_count = access_count + 1, last_accessed = ?, "
                "decay_score = 1.0 WHERE id = ?",
                (now, memory_id),
            )
            if cur.rowcount:
                await conn.execute(
                    "INSERT INTO access_log (id, memory_id, accessed_at, agent_id, query_used) "
                    "VALUES (?,?,?,?,?)",
                    (str(uuid.uuid4()), memory_id, now, agent_id, query),
                )

    async def search_candidates(
        self,
        agent_id: str | None,
        memory_type: MemoryType | None,
        include_compressed: bool,
        *,
        session_id: str | None = None,
    ) -> list[aiosqlite.Row]:
        filters = []
        params = []
        if session_id is None:
            filters.append("m.superseded_by IS NULL")
        else:
            # Agent-wide syntheses have no session. Keep their sources available in session recall.
            filters.append("m.session_id = ?")
            params.append(session_id)
        if agent_id is not None:
            filters.append("m.agent_id = ?")
            params.append(agent_id)
        if memory_type is not None:
            filters.append("m.memory_type = ?")
            params.append(memory_type.value)
        if not include_compressed:
            filters.append("m.is_compressed = 0")
        return await self._db.fetchall(
            "SELECT m.id, m.importance, m.access_count, m.last_accessed, m.memory_type, e.vector "
            "FROM memories m JOIN embeddings e ON m.id = e.memory_id "
            f"WHERE {' AND '.join(filters)} ORDER BY m.created_at, m.id",
            tuple(params),
        )

    async def graph_candidates(self, agent_id: str) -> list[aiosqlite.Row]:
        return await self._db.fetchall(
            "SELECT m.id, m.content, m.memory_type, m.importance, m.decay_score, "
            "m.is_compressed, e.vector FROM memories m JOIN embeddings e ON m.id = e.memory_id "
            "WHERE m.agent_id = ? ORDER BY m.last_accessed DESC, m.id LIMIT 1000",
            (agent_id,),
        )

    async def load_all_embeddings(
        self, agent_id: str | None = None
    ) -> tuple[np.ndarray, list[str]]:
        """Return (matrix shape [N, dim], list of memory_ids) for similarity search."""
        if agent_id is not None:
            rows = await self._db.fetchall(
                """SELECT e.memory_id, e.vector FROM embeddings e
                   JOIN memories m ON m.id = e.memory_id
                   WHERE m.agent_id = ?""",
                (agent_id,),
            )
        else:
            rows = await self._db.fetchall("SELECT memory_id, vector FROM embeddings")

        if not rows:
            return np.empty((0, self._embedder.dimension), dtype=np.float32), []

        ids = [r["memory_id"] for r in rows]
        vectors = np.vstack([self._embedder.bytes_to_vector(r["vector"]) for r in rows])
        return vectors.astype(np.float32), ids

    async def get_stats(self) -> dict:
        total = await self._db.fetchone("SELECT COUNT(*) as cnt FROM memories")
        compressed = await self._db.fetchone(
            "SELECT COUNT(*) as cnt FROM memories WHERE is_compressed = 1"
        )
        avg_decay = await self._db.fetchone("SELECT AVG(decay_score) as avg FROM memories")
        agents = await self._db.fetchone("SELECT COUNT(DISTINCT agent_id) as cnt FROM memories")
        by_type = await self._db.fetchall(
            "SELECT memory_type, COUNT(*) as cnt FROM memories GROUP BY memory_type"
        )
        return {
            "total_memories": total["cnt"] if total else 0,
            "compressed_memories": compressed["cnt"] if compressed else 0,
            "by_type": {r["memory_type"]: r["cnt"] for r in by_type},
            "avg_decay_score": float(avg_decay["avg"]) if avg_decay and avg_decay["avg"] else 0.0,
            "total_agents": agents["cnt"] if agents else 0,
        }

    async def get_compression_log(self, limit: int = 100) -> list[dict]:
        rows = await self._db.fetchall(
            "SELECT * FROM compression_log ORDER BY compressed_at DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in rows]

    async def update_decay_scores(self, updates: list[tuple]) -> None:
        async with self._db.transaction() as conn:
            await conn.executemany(
                "UPDATE memories SET decay_score = ? WHERE id = ? AND last_accessed = ? "
                "AND importance = ?",
                updates,
            )
