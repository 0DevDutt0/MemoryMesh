from __future__ import annotations

import datetime

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    return {"status": "ok", "ts": datetime.datetime.now(datetime.UTC).isoformat()}
