from __future__ import annotations

from threading import Lock

import numpy as np

from memorymesh.core.logging import get_logger

logger = get_logger(__name__)


class Embedder:
    def __init__(self, model_name: str | None = None) -> None:
        from memorymesh.core.config import settings

        self.model_name = model_name or settings.embedding_model
        self._model = None
        self._encode_lock = Lock()
        self.dimension: int = settings.embedding_dim

    def load(self) -> None:
        """Load model synchronously — call via asyncio.to_thread() from async context."""
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model", extra={"model": self.model_name})
        model = SentenceTransformer(self.model_name)
        dimension = model.get_sentence_embedding_dimension()
        if dimension is None or dimension <= 0:
            raise RuntimeError(f"Embedding model {self.model_name!r} did not report a dimension.")
        self._model = model
        self.dimension = dimension
        logger.info("Embedding model ready", extra={"dim": self.dimension})

    def encode(self, text: str | list[str]) -> np.ndarray:
        """Return normalized float32 ndarray. Single text → (dim,). List → (N, dim)."""
        if self._model is None:
            raise RuntimeError("Embedder not loaded — call load() first")
        with self._encode_lock:
            result = self._model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        return result.astype(np.float32)

    def vector_to_bytes(self, vector: np.ndarray) -> bytes:
        return vector.astype(np.float32).tobytes()

    def bytes_to_vector(self, blob: bytes) -> np.ndarray:
        # .copy() is mandatory: np.frombuffer returns a read-only view over the bytes object
        return np.frombuffer(blob, dtype=np.float32).copy()
