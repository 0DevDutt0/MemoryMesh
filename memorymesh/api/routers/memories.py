from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request

from memorymesh.memory.retriever import Retriever
from memorymesh.memory.store import MemoryStore
from memorymesh.memory.types import MemoryType
from memorymesh.schemas.memory import BatchCreateRequest, MemoryCreate, MemoryResponse, MemoryUpdate
from memorymesh.schemas.retrieval import GraphResponse, SearchRequest, SearchResult

router = APIRouter(prefix="/memories", tags=["memories"])


def _store(req: Request) -> MemoryStore:
    return req.app.state.store


def _retriever(req: Request) -> Retriever:
    return req.app.state.retriever


@router.post("/", response_model=MemoryResponse, status_code=201)
async def create_memory(body: MemoryCreate, request: Request) -> MemoryResponse:
    return await _store(request).create(body)


# /search MUST be registered before /{memory_id} to prevent "search" being parsed as an ID
@router.post("/search", response_model=list[SearchResult])
async def search_memories(body: SearchRequest, request: Request) -> list[SearchResult]:
    return await _retriever(request).search(body)


@router.post("/batch", response_model=list[MemoryResponse], status_code=201)
async def batch_create(body: BatchCreateRequest, request: Request) -> list[MemoryResponse]:
    store = _store(request)
    return [await store.create(m) for m in body.memories]


# /agent/{agent_id} MUST be registered before /{memory_id}
@router.get("/agent/{agent_id}", response_model=list[MemoryResponse])
async def list_agent_memories(
    agent_id: str,
    request: Request,
    memory_type: Annotated[MemoryType | None, Query()] = None,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[MemoryResponse]:
    return await _store(request).list_by_agent(agent_id, memory_type, limit, offset)


@router.post("/agent/{agent_id}/graph", response_model=GraphResponse)
async def get_memory_graph(
    agent_id: str,
    request: Request,
    threshold: float = Query(default=0.8, ge=0.0, le=1.0),
) -> GraphResponse:
    return await _retriever(request).get_graph(agent_id, threshold)


@router.get("/{memory_id}", response_model=MemoryResponse)
async def get_memory(memory_id: str, request: Request) -> MemoryResponse:
    memory = await _store(request).get_by_id(memory_id)
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return memory


@router.patch("/{memory_id}", response_model=MemoryResponse)
async def update_memory(memory_id: str, body: MemoryUpdate, request: Request) -> MemoryResponse:
    memory = await _store(request).update(memory_id, body)
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return memory


@router.delete("/{memory_id}", status_code=204)
async def delete_memory(memory_id: str, request: Request) -> None:
    deleted = await _store(request).delete(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
