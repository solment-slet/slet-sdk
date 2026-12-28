"""Notes left for agents of a thread: moderation and manual publishing."""
from __future__ import annotations

from uuid import UUID

from slet_sdk.aelite.schemas.notes import NoteInfo, NoteStatus
from slet_sdk.core.mixins import BaseResource


class NotesResource(BaseResource):
    def _proof(self) -> dict[str, str]:
        secret = self._client.device_store.load()
        return {"X-Device-Secret": secret} if secret else {}

    async def list(self, thread_id: UUID | str, *, status: NoteStatus = "pending") -> list[NoteInfo]:
        data = await self._request(
            "GET", f"/threads/{thread_id}/notes?status={status}", headers=self._proof()
        )
        return [NoteInfo(**n) for n in data["notes"]]

    async def add(self, thread_id: UUID | str, agent: str, text: str, *, status: str = "private") -> None:
        """Owner only. ``published`` notes are visible to guests of the agent."""
        await self._request(
            "POST", f"/threads/{thread_id}/notes",
            body={"agent": agent, "text": text, "status": status}, headers=self._proof(),
        )

    async def review(self, thread_id: UUID | str, note_id: UUID | str, status: str) -> None:
        await self._request(
            "POST", f"/threads/{thread_id}/notes/{note_id}/review",
            body={"status": status}, headers=self._proof(),
        )
