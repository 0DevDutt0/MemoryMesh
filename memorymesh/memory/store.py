from __future__ import annotations

import datetime
import json
import uuid

import numpy as np

from memorymesh.core.database import Database
from memorymesh.core.logging import get_logger
from memorymesh.memory.embedder import Embedder
from memorymesh.memory.types import MemoryType
from memorymesh.schemas.memory import MemoryCreate, MemoryResponse, MemoryUpdate

logger = get_logger(__name__)


def _now() -> str:
    return datetime.datetime.utcnow().isoformat()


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
        memory_id = str(uuid.uuid4())
        now = _now()
        vector = self._embedder.encode(data.content)
        vector_blob = self._embedder.vector_to_bytes(vector)

        await self._db.execute(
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
        await self._db.execute(
            "INSERT INTO embeddings (memory_id, vector) VALUES (?,?)",
            (memory_id, vector_blob),
        )
        await self._db.commit()
        logger.info("Memory created", extra={"id": memory_id, "agent": data.agent_id})
        result = await self.get_by_id(memory_id)
        assert result is not None
        return result

    async def get_by_id(self, memory_id: str) -> MemoryResponse | None:
        row = await self._db.fetchone("SELECT * FROM memories WHERE id = ?", (memory_id,))
        if row is None:
            return None
        return _row_to_response(row)

    async def update(self, memory_id: str, data: MemoryUpdate) -> MemoryResponse | None:
        if not await self.get_by_id(memory_id):
            return None

        updates: list[str] = []
        params: list = []

        if data.content is not None:
            updates.append("content = ?")
            params.append(data.content)
            vector = self._embedder.encode(data.content)
            await self._db.execute(
                "UPDATE embeddings SET vector = ? WHERE memory_id = ?",
                (self._embedder.vector_to_bytes(vector), memory_id),
            )
        if data.importance is not None:
            updates.append("importance = ?")
            params.append(data.importance)
        if data.metadata is not None:
            updates.append("metadata = ?")
            params.append(json.dumps(data.metadata))

        if updates:
            params.append(memory_id)
            await self._db.execute(
                f"UPDATE memories SET {', '.join(updates)} WHERE id = ?",
                tuple(params),
            )
            await self._db.commit()

        return await self.get_by_id(memory_id)

    async def delete(self, memory_id: str) -> bool:
        cur = await self._db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        await self._db.commit()
        return cur.rowcount > 0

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
        now = _now()
        await self._db.execute(
            "UPDATE memories SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
            (now, memory_id),
        )
        await self._db.execute(
            "INSERT INTO access_log (id, memory_id, accessed_at, agent_id, query_used) VALUES (?,?,?,?,?)",
            (str(uuid.uuid4()), memory_id, now, agent_id, query),
        )
        await self._db.commit()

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
            from memorymesh.core.config import settings

            return np.empty((0, settings.embedding_dim), dtype=np.float32), []

        ids = [r["memory_id"] for r in rows]
        vectors = np.vstack([self._embedder.bytes_to_vector(r["vector"]) for r in rows])
        return vectors.astype(np.float32), ids

    async def get_stats(self) -> dict:
        total = await self._db.fetchone("SELECT COUNT(*) as cnt FROM memories")
        compressed = await self._db.fetchone(
            "SELECT COUNT(*) as cnt FROM memories WHERE is_compressed = 1"
        )
        avg_decay = await self._db.fetchone("SELECT AVG(decay_score) as avg FROM memories")
        agents = await self._db.fetchone(
            "SELECT COUNT(DISTINCT agent_id) as cnt FROM memories"
        )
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

    async def update_decay_score(self, memory_id: str, score: float) -> None:
        await self._db.execute(
            "UPDATE memories SET decay_score = ? WHERE id = ?", (score, memory_id)
        )
