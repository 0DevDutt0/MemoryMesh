from __future__ import annotations

import asyncio

import pytest

from memorymesh.core.database import Database
from memorymesh.schemas.memory import MemoryCreate


async def test_legacy_embedding_model_requires_explicit_adoption(db, store, mock_embedder):
    memory = await store.create(MemoryCreate(agent_id="legacy", content="synthetic memory"))
    dimension = mock_embedder.dimension

    with pytest.raises(RuntimeError, match="ADOPT_LEGACY_EMBEDDINGS=true"):
        await db.verify_embedding_model("original-model", dimension)
    with pytest.raises(RuntimeError, match="incompatible"):
        await db.verify_embedding_model("original-model", dimension + 1, adopt_legacy=True)
    assert await db.fetchall("SELECT * FROM embedding_model") == []

    await db.verify_embedding_model("original-model", dimension, adopt_legacy=True)
    await db.verify_embedding_model("original-model", dimension)
    with pytest.raises(RuntimeError, match="Database uses embedding model"):
        await db.verify_embedding_model("original-model", dimension + 1, adopt_legacy=True)
    assert await store.get_by_id(memory.id) == memory


async def test_first_model_registration_serializes_across_connections(db_file):
    first, second = Database(str(db_file)), Database(str(db_file))
    try:
        await first.connect()
        await second.connect()
        outcomes = await asyncio.gather(
            first.verify_embedding_model("model-a", 1024),
            second.verify_embedding_model("model-b", 1024),
            return_exceptions=True,
        )
        assert sum(outcome is None for outcome in outcomes) == 1
        (error,) = [outcome for outcome in outcomes if outcome is not None]
        assert isinstance(error, RuntimeError)
        assert "Database uses embedding model" in str(error)
        winner = "model-a" if outcomes[0] is None else "model-b"
        await first.verify_embedding_model(winner, 1024)
        await second.verify_embedding_model(winner, 1024)
    finally:
        await first.close()
        await second.close()
