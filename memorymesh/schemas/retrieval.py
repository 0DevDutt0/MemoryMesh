from __future__ import annotations

from pydantic import BaseModel, Field

from memorymesh.memory.types import MemoryType
from memorymesh.schemas.memory import MemoryResponse


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    agent_id: str | None = None
    session_id: str | None = Field(
        default=None,
        description="Match this exact session, including sources superseded by agent-wide synthesis.",
    )
    read_only: bool = Field(
        default=False, description="Search without recording accesses or refreshing retention."
    )
    memory_type: MemoryType | None = None
    k: int = Field(default=10, ge=1, le=100)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    include_compressed: bool = True
    include_source: bool = False
    recency_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    importance_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    semantic_weight: float = Field(default=0.5, ge=0.0, le=1.0)


class SearchResult(BaseModel):
    memory: MemoryResponse
    score: float = Field(ge=0.0)
    rank: int


class GraphNode(BaseModel):
    id: str
    label: str
    type: str
    importance: float
    content: str
    decay_score: float
    is_compressed: bool


class GraphEdge(BaseModel):
    source: str
    target: str
    weight: float


class GraphResponse(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
