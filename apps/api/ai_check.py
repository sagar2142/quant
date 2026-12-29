"""What the AI said about the newest choices, for the console -- MASTER_PLAN §20.

Read from the record the evening run writes. Opening a screen never asks Claude
anything: an answer that changed with each refresh would be no record at all.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

from apps.api.auth import ReadAccess
from apps.cli.ai_notes import AI_BOOK, Note, newest_note, note_for
from core.config import settings

__all__ = ["AiCheckResponse", "build_ai_check_router", "last_check"]


class AiCheckResponse(BaseModel):
    #: False when it has been switched off in the settings.
    enabled: bool
    #: None before the first evening it ran. `problem` says when it failed.
    note: Note | None


def last_check(state_dir: Path) -> Note | None:
    """The newest session's check: one that worked, if any attempt did."""
    folder = state_dir / AI_BOOK
    newest = newest_note(folder)
    return note_for(folder, newest.session) if newest else None


def build_ai_check_router(state_dir: Path) -> APIRouter:
    router = APIRouter(tags=["paper"])

    @router.get("/paper/ai-check", response_model=AiCheckResponse, dependencies=[ReadAccess])
    def ai_check() -> AiCheckResponse:
        """The AI's view of each share the algorithm chose, and why."""
        return AiCheckResponse(enabled=settings.ai_check, note=last_check(state_dir))

    return router
