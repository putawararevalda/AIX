"""Structured outputs requested from language models.

Every judgement made by a model is returned as one of these objects and
validated before use. Numbers that come out of a model are inputs to the
engine (classifications, allocations, ratings), never final results.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any, get_args, get_origin

from pydantic import BaseModel, Field, model_validator

from talent_estimation.domain.models import Classification, FindingKind, Involvement, Level


def _is_list_field(annotation: Any) -> bool:
    if get_origin(annotation) is list:
        return True
    return any(get_origin(arg) is list for arg in get_args(annotation))


def _unwrap_json_list(value: str, field_name: str) -> list[Any] | None:
    text = value.strip()
    if not text or text[0] not in "[{":
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict) and isinstance(parsed.get(field_name), list):
        return parsed[field_name]
    return None


class _StructuredModel(BaseModel):
    """Base for structured LLM outputs that tolerates stringified JSON lists."""

    @model_validator(mode="before")
    @classmethod
    def _unwrap_stringified_lists(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        updated: dict[str, Any] | None = None
        for name, field in cls.model_fields.items():
            if name not in data:
                continue
            value = data[name]
            if not isinstance(value, str) or not _is_list_field(field.annotation):
                continue
            unwrapped = _unwrap_json_list(value, name)
            if unwrapped is not None:
                if updated is None:
                    updated = dict(data)
                updated[name] = unwrapped
        return updated if updated is not None else data


class RequestedRole(_StructuredModel):
    """FTE requested for one role in the request document."""

    role: str = Field(description="Kode role dari katalog, misalnya DE.")
    fte: float = Field(ge=0, description="Jumlah FTE yang diminta.")
    evidence: str = Field("", description="Kutipan singkat dari dokumen.")


class RequestExtraction(_StructuredModel):
    """Facts read from the request document."""

    project_name: str = ""
    period_start: date | None = None
    period_end: date | None = None
    requested: list[RequestedRole] = Field(default_factory=list)
    existing: list[RequestedRole] = Field(
        default_factory=list,
        description="Talent yang sudah ada atau sedang bertugas di proyek ini, per role.",
    )
    notes: str = Field("", description="Konteks penting lain dari dokumen, maksimal 5 kalimat.")


class CapabilityJudgement(_StructuredModel):
    """A skill the role needs on the item."""

    pillar: str = Field(description="Nama pilar dari pilar skill role di katalog.")
    skill: str = Field(description="Nama skill persis seperti di pilar katalog.")
    reason: str = Field("", description="Bagian pekerjaan yang membutuhkannya, maks 12 kata.")


class RoleJudgement(_StructuredModel):
    """Judgement of one role on one WBS item."""

    role: str = Field(description="Kode role dari katalog.")
    involvement: Involvement
    steps: int = Field(ge=0, description="Jumlah butir pekerjaan pada deskripsi item.")
    classification: Classification
    classification_reason: str = Field(description="Alasan klasifikasi dan peran, 1-2 kalimat.")
    allocation_fte: float = Field(ge=0, le=5, description="FTE role ini selama jendela item.")
    allocation_reason: str = Field(description="Alasan alokasi, 1 kalimat.")
    quantity: float = Field(1.0, ge=0)
    needs_review: bool = False
    capabilities: list[CapabilityJudgement] = Field(
        default_factory=list,
        description="Semua skill dari katalog role ini yang dibutuhkan item, 1-5 skill.",
    )


class ItemJudgement(_StructuredModel):
    """Roles needed by one WBS item. An empty list means no role in scope."""

    item_id: str
    roles: list[RoleJudgement] = Field(default_factory=list)


class ClassificationBatch(_StructuredModel):
    """Judgements for a batch of WBS items."""

    items: list[ItemJudgement]


class ActorJudgement(_StructuredModel):
    """An external actor for the UCP actor weight."""

    name: str
    category: Classification
    count: float = Field(1.0, ge=0)
    source: str = ""


class RatingChange(_StructuredModel):
    """A UCP factor rating that differs from the neutral value 3."""

    code: str = Field(description="Kode faktor, misalnya T11 atau E3.")
    rating: int = Field(ge=0, le=5)
    evidence: str = Field(description="Bukti tertulis dari dokumen.")


class FactorAssessment(_StructuredModel):
    """Actors and factor ratings of one role."""

    actors: list[ActorJudgement]
    rating_changes: list[RatingChange] = Field(default_factory=list)


class FindingDraft(_StructuredModel):
    """An observation proposed by the reviewer."""

    kind: FindingKind
    message: str
    item_id: str | None = None
    role: str | None = None
    severity: Level = "Sedang"


class ReclassifyRequest(_StructuredModel):
    """A row the reviewer sends back to the estimator."""

    item_id: str
    role: str
    reason: str


class AdditionalItem(_StructuredModel):
    """Work found outside the WBS, for example in meeting notes."""

    name: str
    description: str = ""
    role: str
    involvement: Involvement = "Utama"
    start: date | None = None
    end: date | None = None
    steps: int = 1
    classification: Classification = "Average"
    allocation_fte: float = Field(0.5, ge=0, le=5)
    reason: str = ""
    source: str = ""


class QualityReview(_StructuredModel):
    """Result of the reviewer's quality check."""

    findings: list[FindingDraft] = Field(default_factory=list)
    reclassify: list[ReclassifyRequest] = Field(default_factory=list)
    additional_items: list[AdditionalItem] = Field(default_factory=list)


class TaskJudgement(_StructuredModel):
    """One task inside a breakdown row and the AI assistance that fits it."""

    task: str
    weight: float = Field(ge=0, le=1, description="Porsi tugas dalam baris; total per baris 1.")
    pillar: str = ""
    skill: str = ""
    category: str = Field(description="Kunci kategori bantuan AI dari daftar.")
    confidence: Level = "Sedang"
    prerequisite: str = ""
    reason: str = ""


class RowTasks(_StructuredModel):
    """Tasks of one breakdown row."""

    item_id: str
    role: str
    tasks: list[TaskJudgement]


class AiAssistBatch(_StructuredModel):
    """AI assistance judgements for a batch of rows."""

    rows: list[RowTasks]


class MessageDraft(_StructuredModel):
    """Draft reply to the request."""

    text: str
