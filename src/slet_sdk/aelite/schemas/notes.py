from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

NoteStatus = Literal["pending", "private", "published", "rejected"]


class NoteInfo(BaseModel):
    """A note saved for an agent. Text written by guests is untrusted."""

    id: UUID
    agent: str
    from_agent: str | None = None
    author_id: int
    author_name: str
    text: str
    status: NoteStatus
    #: The screening model considered it an attempt to instruct the agent.
    flagged: bool = False
    created_at: datetime


class NoteCreate(BaseModel):
    agent: str
    text: str = Field(min_length=1, max_length=1000)
    status: Literal["private", "published"] = "private"


class NoteReview(BaseModel):
    status: Literal["private", "published", "rejected"]
