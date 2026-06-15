from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from memorymesh.memory.compressor import Compressor
from memorymesh.memory.store import MemoryStore

router = APIRouter(prefix="/compress", tags=["compression"])


def _compressor(req: Request) -> Compressor:
    return req.app.state.compressor


def _store(req: Request) -> MemoryStore:
    return req.app.state.store


@router.post("/trigger")
async def trigger_auto_compression(request: Request) -> dict:
    """Run the nightly compression pass immediately."""
    return await _compressor(request).run_auto_compression()


@router.post("/memory/{memory_id}/tier1")
async def compress_single_memory(memory_id: str, request: Request) -> dict:
    summary = await _compressor(request).compress_single(memory_id)
    if summary is None:
        raise HTTPException(
            status_code=400,
            detail="Memory not found, already compressed, or compression returned empty",
        )
    return {"memory_id": memory_id, "summary": summary}


@router.post("/agent/{agent_id}/tier2")
async def compress_agent_cluster(
    agent_id: str,
    request: Request,
    max_memories: int = Query(default=20, ge=3, le=100),
) -> dict:
    new_id = await _compressor(request).compress_cluster(agent_id, max_memories)
    if new_id is None:
        raise HTTPException(
            status_code=400,
            detail="Not enough uncompressed episodic memories (minimum 3 required)",
        )
    return {"agent_id": agent_id, "new_semantic_memory_id": new_id}


@router.get("/log")
async def get_compression_log(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
) -> list[dict]:
    return await _store(request).get_compression_log(limit)
