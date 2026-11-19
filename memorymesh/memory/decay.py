from __future__ import annotations

import asyncio
import datetime
import math

from memorymesh.core.logging import get_logger
from memorymesh.memory.types import MemoryType

logger = get_logger(__name__)

_TYPE_MULTIPLIERS: dict[str, float] = {
    MemoryType.SEMANTIC: 2.0,
    MemoryType.PROCEDURAL: 3.0,
    MemoryType.PREFERENCE: 2.5,
    MemoryType.EPISODIC: 1.0,
}


def compute_decay_score(
    importance: float,
    access_count: int,
    last_accessed: datetime.datetime,
    memory_type: str = "episodic",
    decay_rate: float | None = None,
    *,
    now: datetime.datetime | None = None,
) -> float:
    """
    R = exp(-t / S)
    S = type_multiplier * (1 + importance) * (1 + log1p(access_count) * 0.5) / decay_rate
    t = days since last access
    """
    from memorymesh.core.config import settings

    lam = decay_rate if decay_rate is not None else settings.decay_rate
    now = now or datetime.datetime.now(datetime.UTC)
    if last_accessed.tzinfo is None:
        last_accessed = last_accessed.replace(tzinfo=datetime.UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=datetime.UTC)
    days = max(0.0, (now - last_accessed).total_seconds() / 86400.0)
    multiplier = _TYPE_MULTIPLIERS.get(memory_type, 1.0)
    stability = multiplier * (1.0 + importance) * (1.0 + math.log1p(access_count) * 0.5)
    return math.exp(-days * lam / stability)


class DecayEngine:
    def __init__(self, store) -> None:
        self._store = store
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        from memorymesh.core.config import settings

        interval = settings.decay_run_interval_hours * 3600
        self._task = asyncio.create_task(self._loop(interval))
        logger.info("DecayEngine started", extra={"interval_h": settings.decay_run_interval_hours})

    def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            logger.info("DecayEngine stopped")

    async def wait_stopped(self) -> None:
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    async def _loop(self, interval: float) -> None:
        while True:
            try:
                updated = await self.run_once()
                logger.info("DecayEngine cycle complete", extra={"updated": updated})
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.error("DecayEngine cycle error", exc_info=True)
                await asyncio.sleep(60)

    async def run_once(self) -> int:
        rows = await self._store._db.fetchall(
            "SELECT id, importance, access_count, last_accessed, memory_type FROM memories"
        )
        now = datetime.datetime.now(datetime.UTC)
        updates = []
        for row in rows:
            last_accessed = datetime.datetime.fromisoformat(row["last_accessed"])
            new_score = compute_decay_score(
                importance=row["importance"],
                access_count=row["access_count"],
                last_accessed=last_accessed,
                memory_type=row["memory_type"],
                now=now,
            )
            updates.append((new_score, row["id"], row["last_accessed"], row["importance"]))
        if updates:
            await self._store.update_decay_scores(updates)
        return len(updates)
