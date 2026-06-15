from __future__ import annotations

import asyncio
import datetime
import uuid

from memorymesh.core.logging import get_logger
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


class Compressor:
    def __init__(self, store) -> None:
        self._store = store
        self._groq_client = None
        self._mistral_client = None

    def _get_groq(self):
        if self._groq_client is None:
            from groq import AsyncGroq

            from memorymesh.core.config import settings

            self._groq_client = AsyncGroq(api_key=settings.groq_api_key)
        return self._groq_client

    def _get_mistral(self):
        if self._mistral_client is None:
            from memorymesh.core.config import settings

            try:
                from mistralai import Mistral
            except ImportError:
                from mistralai.client import Mistral  # type: ignore[no-redef]

            self._mistral_client = Mistral(api_key=settings.mistral_api_key)
        return self._mistral_client

    async def compress_single(self, memory_id: str) -> str | None:
        """Tier 1: summarise one memory via Groq. Returns compressed text or None."""
        from memorymesh.core.config import settings

        memory = await self._store.get_by_id(memory_id)
        if memory is None or memory.is_compressed:
            return None

        prompt = _TIER1_PROMPT.format(content=memory.content)
        client = self._get_groq()
        response = await client.chat.completions.create(
            model=settings.groq_model_tier1,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.1,
        )
        summary = response.choices[0].message.content.strip()

        await self._store._db.execute(
            "INSERT INTO compression_log (id, memory_id, original_content, compressed_at, model_used) "
            "VALUES (?,?,?,?,?)",
            (
                str(uuid.uuid4()),
                memory_id,
                memory.content,
                datetime.datetime.utcnow().isoformat(),
                settings.groq_model_tier1,
            ),
        )
        await self._store._db.execute(
            "UPDATE memories SET summary = ?, is_compressed = 1 WHERE id = ?",
            (summary, memory_id),
        )
        await self._store._db.commit()
        logger.info("Tier-1 compression done", extra={"memory_id": memory_id})
        return summary

    async def compress_cluster(self, agent_id: str, max_memories: int | None = None) -> str | None:
        """Tier 2: merge N episodic memories → 1 semantic memory via Mistral."""
        from memorymesh.core.config import settings

        n = max_memories or settings.compress_cluster_size
        rows = await self._store._db.fetchall(
            "SELECT id, content FROM memories "
            "WHERE agent_id = ? AND memory_type = ? AND is_compressed = 0 "
            "ORDER BY created_at ASC LIMIT ?",
            (agent_id, MemoryType.EPISODIC.value, n),
        )
        if len(rows) < 3:
            return None

        memories_text = "\n---\n".join(f"[{i + 1}] {r['content']}" for i, r in enumerate(rows))
        prompt = _TIER2_PROMPT.format(memories=memories_text)

        client = self._get_mistral()
        response = await client.chat.complete_async(
            model=settings.mistral_model_tier2,
            messages=[{"role": "user", "content": prompt}],
        )
        synthesis = response.choices[0].message.content.strip()

        source_ids = [r["id"] for r in rows]
        new_memory = await self._store.create(
            MemoryCreate(
                content=synthesis,
                agent_id=agent_id,
                memory_type=MemoryType.SEMANTIC,
                importance=0.8,
                metadata={"compressed_from": source_ids, "source_count": len(source_ids)},
            )
        )
        for mid in source_ids:
            await self._store._db.execute(
                "UPDATE memories SET is_compressed = 1, summary = ? WHERE id = ?",
                (f"Synthesized into {new_memory.id}", mid),
            )
        await self._store._db.commit()
        logger.info(
            "Tier-2 compression done",
            extra={"agent": agent_id, "sources": len(source_ids), "new_id": new_memory.id},
        )
        return new_memory.id

    async def run_auto_compression(self) -> dict:
        """Nightly background compression pass. Returns stats."""
        from memorymesh.core.config import settings

        cutoff = (
            datetime.datetime.utcnow() - datetime.timedelta(days=settings.compress_age_days)
        ).isoformat()

        candidates = await self._store._db.fetchall(
            "SELECT id FROM memories WHERE is_compressed = 0 AND created_at < ? LIMIT ?",
            (cutoff, settings.compress_max_per_night),
        )

        tier1_ok = 0
        tier1_err = 0
        for row in candidates:
            try:
                result = await self.compress_single(row["id"])
                if result:
                    tier1_ok += 1
                await asyncio.sleep(0.1)
            except Exception:
                logger.error("Tier-1 auto-compress failed", extra={"id": row["id"]}, exc_info=True)
                tier1_err += 1

        agents_q = await self._store._db.fetchall(
            "SELECT DISTINCT agent_id FROM memories WHERE memory_type = ? AND is_compressed = 0",
            (MemoryType.EPISODIC.value,),
        )
        tier2_ok = 0
        for row in agents_q:
            try:
                result = await self.compress_cluster(row["agent_id"])
                if result:
                    tier2_ok += 1
            except Exception:
                logger.error(
                    "Tier-2 auto-compress failed",
                    extra={"agent": row["agent_id"]},
                    exc_info=True,
                )

        return {"tier1_compressed": tier1_ok, "tier1_errors": tier1_err, "tier2_merged": tier2_ok}
