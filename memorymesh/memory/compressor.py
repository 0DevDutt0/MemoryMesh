from __future__ import annotations

import asyncio
import datetime
import uuid

import aiosqlite

from memorymesh.core.config import settings
from memorymesh.core.logging import get_logger
from memorymesh.memory.store import MemoryStore, utc_now
from memorymesh.memory.types import MemoryType
from memorymesh.schemas.memory import MemoryCreate

logger = get_logger(__name__)

_TIER1_PROMPT = (
    "Compress the following AI agent memory into a concise summary (2-3 sentences max). "
    "Preserve all key facts, entities, names, and temporal context. "
    "Output only the compressed summary — no preamble.\n\nMemory:\n{content}"
)

_TIER2_PROMPT = (
    "You are synthesizing a cluster of related AI agent memories into a single unified semantic memory. "
    "Merge the key information across all entries into one coherent knowledge representation (3-5 sentences). "
    "Preserve all important facts and relationships. Output only the synthesized summary.\n\nMemories:\n{memories}"
)


class CompressionUnavailable(RuntimeError):
    """A compression provider is missing its API key."""


class Compressor:
    def __init__(self, store: MemoryStore) -> None:
        self._store = store
        self._groq_client = None
        self._mistral_client = None

    def _get_groq(self):
        if self._groq_client is None:
            if not settings.groq_api_key:
                raise CompressionUnavailable("Set GROQ_API_KEY to enable Tier 1 compression.")
            try:
                from groq import AsyncGroq
            except ImportError as exc:
                raise CompressionUnavailable("Install the compression extra to use Groq.") from exc

            self._groq_client = AsyncGroq(api_key=settings.groq_api_key)
        return self._groq_client

    def _get_mistral(self):
        if self._mistral_client is None:
            if not settings.mistral_api_key:
                raise CompressionUnavailable("Set MISTRAL_API_KEY to enable Tier 2 compression.")
            try:
                from mistralai import Mistral
            except ImportError:
                try:
                    from mistralai.client import Mistral
                except ImportError as exc:
                    raise CompressionUnavailable(
                        "Install the compression extra to use Mistral."
                    ) from exc

            self._mistral_client = Mistral(api_key=settings.mistral_api_key)
        return self._mistral_client

    async def compress_single(self, memory_id: str, *, cutoff: str | None = None) -> str | None:
        row = await self._store._db.fetchone(
            "SELECT content, content_revision FROM memories WHERE id = ? AND is_compressed = 0",
            (memory_id,),
        )
        if row is None:
            return None

        model = settings.groq_model_tier1
        client = self._get_groq()
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": _TIER1_PROMPT.format(content=row["content"])}],
            max_tokens=256,
            temperature=0.1,
        )
        summary = self._response_text(response)
        if not summary or len(summary) >= len(row["content"]):
            return None

        async with self._store._db.transaction() as conn:
            updated = await conn.execute(
                "UPDATE memories SET summary = ?, is_compressed = 1 "
                "WHERE id = ? AND is_compressed = 0 AND content_revision = ? "
                "AND (? IS NULL OR last_accessed <= ?)",
                (summary, memory_id, row["content_revision"], cutoff, cutoff),
            )
            if not updated.rowcount:
                return None
            await self._log(conn, [(memory_id, row["content"])], model)
        logger.info("Tier-1 compression done", extra={"memory_id": memory_id})
        return summary

    async def compress_cluster(
        self, agent_id: str, max_memories: int | None = None, *, cutoff: str | None = None
    ) -> str | None:
        limit = max_memories if max_memories is not None else settings.compress_cluster_size
        if not 3 <= limit <= 100:
            raise ValueError("Tier 2 cluster size must be between 3 and 100.")
        sql = (
            "SELECT id, content, summary, content_revision FROM memories "
            "WHERE agent_id = ? AND memory_type = ? AND superseded_by IS NULL "
        )
        params = (agent_id, MemoryType.EPISODIC.value)
        if cutoff is not None:
            sql += "AND created_at <= ? AND last_accessed <= ? "
            params += (cutoff, cutoff)
        rows = await self._store._db.fetchall(
            sql + "ORDER BY created_at ASC, id ASC LIMIT ?", (*params, limit)
        )
        if len(rows) < 3:
            return None

        memories_text = "\n---\n".join(
            f"[{i}] {row['summary'] or row['content']}" for i, row in enumerate(rows, 1)
        )
        model = settings.mistral_model_tier2
        client = self._get_mistral()
        response = await client.chat.complete_async(
            model=model,
            messages=[{"role": "user", "content": _TIER2_PROMPT.format(memories=memories_text)}],
            max_tokens=700,
        )
        synthesis = self._response_text(response)
        if not synthesis or len(synthesis) > 10_000:
            return None

        source_ids = [row["id"] for row in rows]
        revisions = {row["id"]: row["content_revision"] for row in rows}
        memory = MemoryCreate(
            content=synthesis,
            agent_id=agent_id,
            memory_type=MemoryType.SEMANTIC,
            importance=0.8,
            metadata={"compressed_from": source_ids, "source_count": len(source_ids)},
        )
        vector = await self._store.encode_blob(synthesis)
        placeholders = ",".join("?" for _ in source_ids)
        async with self._store._db.transaction() as conn:
            async with conn.execute(
                f"SELECT id, content_revision, superseded_by, last_accessed FROM memories "
                f"WHERE id IN ({placeholders})",
                tuple(source_ids),
            ) as cursor:
                current = await cursor.fetchall()
            if {row["id"]: row["content_revision"] for row in current} != revisions:
                return None
            existing = {row["superseded_by"] for row in current}
            if existing != {None}:
                return existing.pop() if len(existing) == 1 else None
            if cutoff is not None and any(row["last_accessed"] > cutoff for row in current):
                return None

            new_id = await self._store.insert_memory(conn, memory, vector)
            await conn.executemany(
                "UPDATE memories SET is_compressed = 1, superseded_by = ? WHERE id = ?",
                [(new_id, source_id) for source_id in source_ids],
            )
            await self._log(conn, [(row["id"], row["content"]) for row in rows], model)
        logger.info("Tier-2 compression done", extra={"agent": agent_id, "new_id": new_id})
        return new_id

    @staticmethod
    def _response_text(response) -> str:
        if not response.choices:
            return ""
        content = response.choices[0].message.content
        return content.strip() if isinstance(content, str) else ""

    @staticmethod
    async def _log(
        conn: aiosqlite.Connection, originals: list[tuple[str, str]], model: str
    ) -> None:
        when = utc_now().isoformat()
        await conn.executemany(
            "INSERT INTO compression_log (id, memory_id, original_content, compressed_at, model_used) "
            "VALUES (?, ?, ?, ?, ?)",
            [(str(uuid.uuid4()), memory_id, text, when, model) for memory_id, text in originals],
        )

    async def run_auto_compression(self) -> dict:
        cutoff = (utc_now() - datetime.timedelta(days=settings.compress_age_days)).isoformat()
        stats = {"tier1_compressed": 0, "tier1_errors": 0, "tier2_merged": 0, "tier2_errors": 0}
        if settings.groq_api_key:
            candidates = await self._store._db.fetchall(
                "SELECT id FROM memories WHERE is_compressed = 0 AND created_at <= ? "
                "AND last_accessed <= ? ORDER BY created_at, id LIMIT ?",
                (cutoff, cutoff, settings.compress_max_per_night),
            )
            for row in candidates:
                try:
                    if await self.compress_single(row["id"], cutoff=cutoff):
                        stats["tier1_compressed"] += 1
                    await asyncio.sleep(0.1)
                except Exception:
                    logger.exception("Tier-1 compression failed", extra={"id": row["id"]})
                    stats["tier1_errors"] += 1

        if settings.mistral_api_key:
            agents = await self._store._db.fetchall(
                "SELECT agent_id FROM memories WHERE memory_type = ? AND superseded_by IS NULL "
                "AND created_at <= ? AND last_accessed <= ? GROUP BY agent_id HAVING COUNT(*) >= 3",
                (MemoryType.EPISODIC.value, cutoff, cutoff),
            )
            for row in agents:
                try:
                    if await self.compress_cluster(row["agent_id"], cutoff=cutoff):
                        stats["tier2_merged"] += 1
                except Exception:
                    logger.exception("Tier-2 compression failed", extra={"agent": row["agent_id"]})
                    stats["tier2_errors"] += 1
        return stats
