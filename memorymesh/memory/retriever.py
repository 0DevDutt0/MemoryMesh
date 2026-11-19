from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import numpy as np

from memorymesh.core.logging import get_logger
from memorymesh.memory.decay import compute_decay_score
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


def _importance_score(importance: float, access_count: int) -> float:
    return min(1.0, importance + min(access_count * 0.02, 0.3))


def _cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Inner product on unit vectors = cosine similarity. Tries FAISS, falls back to numpy."""
    try:
        import faiss  # type: ignore[import-untyped]

        dim = matrix.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(matrix)
        scores, indices = index.search(query.reshape(1, -1), matrix.shape[0])
        scores_by_row = np.zeros(matrix.shape[0], dtype=np.float32)
        valid = indices[0] >= 0
        scores_by_row[indices[0, valid]] = scores[0, valid]
        return scores_by_row
    except ImportError:
        return matrix @ query


class Retriever:
    def __init__(self, store: MemoryStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    async def search(self, request: SearchRequest) -> list[SearchResult]:
        rows = await self._store.search_candidates(
            request.agent_id, request.memory_type, request.include_compressed
        )
        if not rows:
            return []

        query_vector = await asyncio.to_thread(self._embedder.encode, request.query)
        matrix = np.vstack([self._embedder.bytes_to_vector(row["vector"]) for row in rows])
        semantic_scores = await asyncio.to_thread(_cosine_scores, query_vector, matrix)
        semantic_scores = np.clip(semantic_scores, 0.0, 1.0)

        now = datetime.now(UTC)
        scored: list[tuple[float, str]] = []
        for i, row in enumerate(rows):
            retention = compute_decay_score(
                importance=row["importance"],
                access_count=row["access_count"],
                last_accessed=datetime.fromisoformat(row["last_accessed"]),
                memory_type=row["memory_type"],
                now=now,
            )
            importance = _importance_score(row["importance"], row["access_count"])
            score = (
                request.semantic_weight * float(semantic_scores[i])
                + request.recency_weight * retention
                + request.importance_weight * importance
            )
            scored.append((score, row["id"]))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[SearchResult] = []
        for score, memory_id in scored:
            if score < request.min_score or len(results) == request.k:
                break
            memory = await self._store.get_by_id(memory_id)
            if memory is None or memory.superseded_by is not None:
                continue
            if not request.include_compressed and memory.is_compressed:
                continue
            if not request.include_source and memory.is_compressed and memory.summary:
                memory = memory.model_copy(update={"content": memory.summary, "summary": None})
            await self._store.record_access(memory_id, request.agent_id or "system", request.query)
            results.append(
                SearchResult(memory=memory, score=round(score, 6), rank=len(results) + 1)
            )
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
                        edges.append(
                            GraphEdge(source=ids[i], target=ids[j], weight=round(weight, 4))
                        )

        return GraphResponse(nodes=nodes, edges=edges)
