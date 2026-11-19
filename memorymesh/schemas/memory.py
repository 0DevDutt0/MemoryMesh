from __future__ import annotations

import datetime

from pydantic import BaseModel, Field

from memorymesh.memory.types import MemoryType


class MemoryCreate(BaseModel):
    content: str = Field(..., min_length=1, max_length=10_000)
    agent_id: str = Field(..., min_length=1, max_length=255)
    session_id: str | None = None
    memory_type: MemoryType = MemoryType.EPISODIC
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    metadata: dict = Field(default_factory=dict)


class MemoryUpdate(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=10_000)
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata: dict | None = None


class MemoryResponse(BaseModel):
    id: str
    agent_id: str
    session_id: str | None
    memory_type: MemoryType
    content: str
    summary: str | None
    importance: float
    access_count: int
    last_accessed: datetime.datetime
    created_at: datetime.datetime
    metadata: dict
    is_compressed: bool
    decay_score: float
    superseded_by: str | None = None

    model_config = {"from_attributes": True}


class BatchCreateRequest(BaseModel):
    memories: list[MemoryCreate] = Field(..., min_length=1, max_length=100)
