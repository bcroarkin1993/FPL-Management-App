"""``/api/ready``: is the API up, and which gameweek does it think it is."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/ready")
def ready() -> dict:
    return {"ok": True}
