from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import MagicMock

import numpy as np
import pytest

from memorymesh.core.database import Database
from memorymesh.memory.compressor import Compressor
from memorymesh.memory.decay import DecayEngine
from memorymesh.memory.embedder import Embedder
from memorymesh.memory.retriever import Retriever
from memorymesh.memory.store import MemoryStore

_EMBED_DIM = 1024


@pytest.fixture
def db_file():
    with NamedTemporaryFile(prefix="memorymesh-test-", suffix=".db", dir=".", delete=False) as temp:
        path = Path(temp.name).resolve()
    try:
        yield path
    finally:
        for suffix in ("", "-shm", "-wal"):
            path.with_name(path.name + suffix).unlink(missing_ok=True)


@pytest.fixture
def mock_embedder() -> Embedder:
    """Mock Embedder returning deterministic 1024-dim float32 unit vectors."""
    embedder = MagicMock(spec=Embedder)
    embedder.model_name = "memorymesh-test"
    embedder.dimension = _EMBED_DIM

    def fake_encode(text, **kwargs):
        if isinstance(text, list):
            vecs = np.stack([_text_to_vec(t) for t in text])
            return vecs.astype(np.float32)
        return _text_to_vec(text).astype(np.float32)

    def _text_to_vec(t: str) -> np.ndarray:
        seed = abs(hash(t)) % (2**31)
        rng = np.random.RandomState(seed)
        v = rng.randn(_EMBED_DIM).astype(np.float32)
        norm = np.linalg.norm(v)
        return v / (norm if norm > 0 else 1.0)

    embedder.encode.side_effect = fake_encode
    embedder.vector_to_bytes.side_effect = lambda v: v.astype(np.float32).tobytes()
    embedder.bytes_to_vector.side_effect = lambda b: np.frombuffer(b, dtype=np.float32).copy()
    return embedder


@pytest.fixture
async def db() -> Database:
    database = Database(db_path=":memory:")
    await database.connect()
    yield database
    await database.close()


@pytest.fixture
async def store(db: Database, mock_embedder: Embedder) -> MemoryStore:
    return MemoryStore(db, mock_embedder)


@pytest.fixture
async def retriever(store: MemoryStore, mock_embedder: Embedder) -> Retriever:
    return Retriever(store, mock_embedder)


@pytest.fixture
async def compressor(store: MemoryStore) -> Compressor:
    return Compressor(store)


@pytest.fixture
async def decay_engine(store: MemoryStore) -> DecayEngine:
    return DecayEngine(store)


@pytest.fixture
def mock_groq_response():
    """Mock Groq API response for tier-1 compression."""
    response = MagicMock()
    response.choices[
        0
    ].message.content = "Compressed: user prefers concise responses and dark mode."
    return response


@pytest.fixture
def mock_mistral_response():
    """Mock Mistral API response for tier-2 compression."""
    response = MagicMock()
    response.choices[
        0
    ].message.content = "Synthesized semantic memory covering multiple user events."
    return response
