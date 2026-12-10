from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from memorymesh.api.routers import compress, health, memories
from memorymesh.core.config import settings
from memorymesh.core.database import Database
from memorymesh.core.logging import get_logger, setup_logging
from memorymesh.memory.compressor import Compressor
from memorymesh.memory.decay import DecayEngine
from memorymesh.memory.embedder import Embedder
from memorymesh.memory.retriever import Retriever
from memorymesh.memory.store import MemoryStore

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    logger.info("MemoryMesh starting up")

    db = Database()
    await db.connect()

    try:
        embedder = Embedder()
        await asyncio.to_thread(embedder.load)
        await db.verify_embedding_model(
            embedder.model_name, embedder.dimension, adopt_legacy=settings.adopt_legacy_embeddings
        )
        store = MemoryStore(db, embedder)
        decay_engine = DecayEngine(store)
        app.state.store = store
        app.state.retriever = Retriever(store, embedder)
        app.state.compressor = Compressor(store)
        app.state.db = db

        decay_engine.start()
        try:
            logger.info("MemoryMesh ready")
            yield
        finally:
            logger.info("MemoryMesh shutting down")
            decay_engine.stop()
            await decay_engine.wait_stopped()
    finally:
        await db.close()


app = FastAPI(
    title="MemoryMesh",
    description="Local-first persistent memory for AI agents over REST and MCP.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(memories.router, prefix="/v1")
app.include_router(compress.router, prefix="/v1")


@app.get("/v1/stats")
async def get_stats(request: Request) -> dict:
    store: MemoryStore = request.app.state.store
    return await store.get_stats()


def run_server() -> None:
    import uvicorn

    uvicorn.run(
        "memorymesh.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    run_server()
