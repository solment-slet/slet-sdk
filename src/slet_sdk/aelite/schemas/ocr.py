from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PipelineType(str, Enum):
    classic   = "classic"    # PaddleOCR det+rec, no layout analysis — fast
    structure = "structure"  # PPStructureV3 — layout, tables, reading order
    vl = "vl"


# ─────────────────────────────────────────────────────────────────────────────
# HTTP — Classic OCR
# ─────────────────────────────────────────────────────────────────────────────

class TextBlock(BaseModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[int] = Field(description="[x1, y1, x2, y2] in pixels")


class OCRResponse(BaseModel):
    pipeline: PipelineType
    blocks: list[TextBlock]
    plain_text: str = Field(description="All blocks joined with newlines")
    combined_text: str | None = Field(
        None,
        description="Like plain_text, but all line breaks with hyphens are combined into words.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# HTTP — VL OCR
# ─────────────────────────────────────────────────────────────────────────────


class VLTask(str, Enum):
    """Preset task prompts of PaddleOCR-VL."""
    ocr = "ocr"
    table = "table"
    formula = "formula"
    chart = "chart"
    seal = "seal"
    spotting = "spotting"


class SpottingBlock(BaseModel):
    text: str
    bbox: list[int] = Field(description="[x1, y1, x2, y2] in pixels of the original image")
    polygon: list[list[int]] | None = Field(
        None,
        description="4 points [[x, y], ...] in pixels of the original image "
                    "(top-left, top-right, bottom-right, bottom-left), if the model returned 8 coordinates",
    )


class VLOCRResponse(BaseModel):
    """VL-pipeline response. `parsed` is populated only if the client sends a `response_schema`."""
    pipeline: PipelineType
    plain_text: str = Field(..., description="Raw text, markdown, or JSON string returned by the model")
    combined_text: str | None = Field(
        None,
        description="Like plain_text, but all line breaks with hyphens are combined into words.",
    )
    parsed: dict[str, Any] | None = Field(
        None,
        description=(
            "Parsed JSON object. Populated only if a `response_schema`"
            "was provided and the model's response is valid."
        )
    )
    spotting: list[SpottingBlock] | None = Field(
        None,
        description="Text lines with coordinates. Populated only for the `spotting` task. "
                    "In this case plain_text contains clean text without location tokens.",
    )