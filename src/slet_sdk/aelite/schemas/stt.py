"""Answers of the STT service."""
from typing import Literal

from pydantic import BaseModel, Field


class TranscriptSegment(BaseModel):
    text: str
    start_ms: int
    end_ms: int


class Transcription(BaseModel):
    text: str = Field(description="Empty if no words were recognized")
    duration_ms: int
    asr_ms: int = Field(description="Time spent on the server")
    segments: list[TranscriptSegment] = Field(default_factory=list)


class STTEvent(BaseModel):
    """
    ``partial``: the current guess for the segment being spoken, replaced by the
    next one. ``segment``: a finished part. ``final``: the whole text.
    """

    type: Literal["partial", "segment", "final", "error"]
    id: int = 0
    text: str = ""
    start_ms: int | None = None
    end_ms: int | None = None
    duration_ms: int | None = None
    asr_ms: int | None = None
    segments: list[TranscriptSegment] | None = None
    message: str | None = None
