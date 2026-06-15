from __future__ import annotations

import datetime
import math

import numpy as np

from memorymesh.core.logging import get_logger
from memorymesh.memory.embedder import Embedder
from memorymesh.memory.store import MemoryStore
from memorymesh.schemas.retrieval import (
    GraphEdge,
    GraphNode,
    GraphResponse,
    SearchRequest,
    SearchResult,
)

logger = get_logger(__name__)


def _recency_score(last_accessed: datetime.datetime, importance: float) -> float:
    """Exponential decay from last access time, boosted by importance."""
    days = max(0.0, (datetime.datetime.utcnow() - last_accessed).total_seconds() / 86400.0)
    lam = 0.1 * (1.0 + importance)
    return math.exp(-lam * days)


def _importance_score(importance: float, access_count: int) -> float:
    return min(1.0, importance + min(access_count * 0.02, 0.3))


def _cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Inner product on unit vectors = cosine similarity. Tries FAISS, falls back to numpy."""
    try:
        import faiss  # type: ignore[import-untyped]

        dim = matrix.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(matrix)
        scores, _ = index.search(query.reshape(1, -1), matrix.shape[0])
        return scores[0]
    except ImportError:
        return matrix @ query


class Retriever:
    def __init__(self, store: MemoryStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    async def search(self, request: SearchRequest) -> list[SearchResult]:
        query_vector = self._embedder.encode(request.query)
        matrix, memory_ids = await self._store.load_all_embeddings(request.agent_id)

        if len(memory_ids) == 0:
            return []

        semantic_scores = _cosine_scores(query_vector, matrix)
        semantic_scores = np.clip(semantic_scores, 0.0, 1.0)

        rows = await self._store._db.fetchall(
            f"SELECT id, importance, access_count, last_accessed, memory_type, is_compressed "
            f"FROM memories WHERE id IN ({','.join('?' * len(memory_ids))})",
            tuple(memory_ids),
        )
        row_map = {r["id"]: r for r in rows}

        scored: list[tuple[float, int]] = []
        for i, mid in enumerate(memory_ids):
            row = row_map.get(mid)
            if row is None:
                continue
            if request.memory_type and row["memory_type"] != request.memory_type.value:
                continue
            if not request.include_compressed and row["is_compressed"]:
                continue

            last_accessed = datetime.datetime.fromisoformat(row["last_accessed"])
            rec = _recency_score(last_accessed, row["importance"])
            imp = _importance_score(row["importance"], row["access_count"])

            score = (
                request.semantic_weight * float(semantic_scores[i])
                + request.recency_weight * rec
                + request.importance_weight * imp
            )
            scored.append((score, i))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = [(s, i) for s, i in scored if s >= request.min_score][: request.k]

        results: list[SearchResult] = []
        for rank, (score, idx) in enumerate(top, 1):
            mid = memory_ids[idx]
            memory = await self._store.get_by_id(mid)
            if memory is None:
                continue
            await self._store.record_access(mid, request.agent_id or "system", request.query)
            results.append(SearchResult(memory=memory, score=round(score, 6), rank=rank))

        return results

    async def get_graph(self, agent_id: str, threshold: float = 0.8) -> GraphResponse:
        matrix, ids = await self._store.load_all_embeddings(agent_id)
        memories = await self._store.list_by_agent(agent_id, limit=1000)

        id_set = set(ids)
        nodes = [
            GraphNode(
                id=m.id,
                label=m.content[:60] + ("…" if len(m.content) > 60 else ""),
                type=m.memory_type.value,
                importance=m.importance,
                content=m.content,
                decay_score=m.decay_score,
                is_compressed=m.is_compressed,
            )
            for m in memories
            if m.id in id_set
        ]

        edges: list[GraphEdge] = []
        if matrix.shape[0] >= 2:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            normed = matrix / norms
            sim = normed @ normed.T

            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    weight = float(sim[i, j])
                    if weight >= threshold:
                        edges.append(GraphEdge(source=ids[i], target=ids[j], weight=round(weight, 4)))

        return GraphResponse(nodes=nodes, edges=edges)
