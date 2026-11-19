from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request

from memorymesh.memory.compressor import CompressionUnavailable, Compressor
from memorymesh.memory.store import MemoryStore

router = APIRouter(prefix="/compress", tags=["compression"])


def _compressor(req: Request) -> Compressor:
    return req.app.state.compressor


def _store(req: Request) -> MemoryStore:
    return req.app.state.store


@router.post("/trigger")
async def trigger_auto_compression(request: Request) -> dict:
    """Run an age-based compression pass for configured providers."""
    return await _compressor(request).run_auto_compression()


@router.post("/memory/{memory_id}/tier1")
async def compress_single_memory(memory_id: str, request: Request) -> dict:
    try:
        summary = await _compressor(request).compress_single(memory_id)
    except CompressionUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if summary is None:
        raise HTTPException(
            status_code=400,
            detail="No shorter summary was saved. The memory may be missing, edited, or compressed.",
        )
    return {"memory_id": memory_id, "summary": summary}


@router.post("/agent/{agent_id}/tier2")
async def compress_agent_cluster(
    agent_id: str,
    request: Request,
    max_memories: Annotated[int | None, Query(ge=3, le=100)] = None,
) -> dict:
    try:
        new_id = await _compressor(request).compress_cluster(agent_id, max_memories)
    except CompressionUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if new_id is None:
        raise HTTPException(
            status_code=400,
            detail="No synthesis was saved. A merge requires at least 3 eligible episodic memories.",
        )
    return {"agent_id": agent_id, "new_semantic_memory_id": new_id}


@router.get("/log")
async def get_compression_log(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
) -> list[dict]:
    return await _store(request).get_compression_log(limit)
