"""Pydantic schemas for repository data, drafts, sessions, and validation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

ExperienceType = Literal["work", "project", "education", "certification", "skill"]
SessionStatus = Literal["draft", "needs_revision", "approved"]
LlmMode = Literal["mock", "live"]
MockScenario = Literal["success", "missing_required_experience"]
SectionName = Literal["summary", "experience", "projects", "skills", "education", "certifications"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


def normalize_label(value: str) -> str:
    return " ".join(value.strip().lower().split())


class Bullet(BaseModel):
    id: str
    text: str = Field(min_length=1)
    labels: list[str] = Field(default_factory=list)

    @field_validator("labels")
    @classmethod
    def _clean_labels(cls, labels: list[str]) -> list[str]:
        return _unique_labels(labels)


class Experience(BaseModel):
    id: str
    type: ExperienceType
    labels: list[str] = Field(default_factory=list)
    title: str = Field(min_length=1)
    organization: str = Field(min_length=1)
    location: str | None = None
    start: str | None = None
    end: str | None = None
    bullets: list[Bullet] = Field(default_factory=list)
    notes: str | None = None

    @field_validator("labels")
    @classmethod
    def _clean_labels(cls, labels: list[str]) -> list[str]:
        return _unique_labels(labels)

    @model_validator(mode="after")
    def _unique_bullet_ids(self) -> Experience:
        ids = [bullet.id for bullet in self.bullets]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Experience {self.id} has duplicate bullet IDs")
        return self


class ExperienceRepository(BaseModel):
    experiences: list[Experience] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_experience_and_bullet_ids(self) -> ExperienceRepository:
        experience_ids = [item.id for item in self.experiences]
        if len(experience_ids) != len(set(experience_ids)):
            raise ValueError("Duplicate experience IDs in repository")

        bullet_ids = [bullet.id for item in self.experiences for bullet in item.bullets]
        if len(bullet_ids) != len(set(bullet_ids)):
            raise ValueError("Duplicate bullet IDs in repository")
        return self

    def by_id(self) -> dict[str, Experience]:
        return {item.id: item for item in self.experiences}

    def bullets_by_id(self) -> dict[str, tuple[Experience, Bullet]]:
        mapping: dict[str, tuple[Experience, Bullet]] = {}
        for experience in self.experiences:
            for bullet in experience.bullets:
                mapping[bullet.id] = (experience, bullet)
        return mapping


class Constraints(BaseModel):
    """Mandatory rules. Later stages check these in code, never with an LLM."""

    max_total_bullets: int = Field(ge=1)
    max_bullet_chars: int = Field(ge=1)
    max_summary_chars: int = Field(ge=1)
    required_experience_ids: list[str] = Field(default_factory=list)
    forbidden_experience_ids: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    required_sections: list[SectionName] = Field(default_factory=list)
    require_source_ids: bool = True
    lock_identity_fields: bool = True

    @field_validator("required_experience_ids", "forbidden_experience_ids")
    @classmethod
    def _unique_ids(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values if value.strip()]
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("Constraint ID lists must not contain duplicates")
        return cleaned

    @field_validator("required_skills")
    @classmethod
    def _clean_skills(cls, skills: list[str]) -> list[str]:
        return _unique_labels(skills)

    @field_validator("required_sections")
    @classmethod
    def _unique_sections(cls, sections: list[SectionName]) -> list[SectionName]:
        if len(sections) != len(set(sections)):
            raise ValueError("required_sections must not contain duplicates")
        return sections


class Preferences(BaseModel):
    """Presentation guidance. Mismatches are warnings, not approval blockers."""

    tone: str = "concise"
    include_summary: bool = True
    section_order: list[SectionName] = Field(
        default_factory=lambda: ["summary", "experience", "skills", "education"]
    )
    date_format: str = "MMM YYYY"
    target_length: str = "one_page"


class JobDescription(BaseModel):
    title: str = ""
    company: str = ""
    description: str = Field(min_length=1)


class TracedText(BaseModel):
    text: str
    source_experience_ids: list[str] = Field(default_factory=list)
    source_bullet_ids: list[str] = Field(default_factory=list)


class DraftBullet(BaseModel):
    text: str
    source_bullet_ids: list[str] = Field(default_factory=list)


class DraftEntry(BaseModel):
    """One resume entry. Identity fields are copied from the source experience."""

    experience_id: str
    title: str
    organization: str
    location: str | None = None
    start: str | None = None
    end: str | None = None
    bullets: list[DraftBullet] = Field(default_factory=list)


class DraftSection(BaseModel):
    name: SectionName
    entries: list[DraftEntry] = Field(default_factory=list)
    skill_lines: list[TracedText] = Field(default_factory=list)


class ResumeDraft(BaseModel):
    summary: TracedText | None = None
    sections: list[DraftSection] = Field(default_factory=list)

    def entries(self) -> list[DraftEntry]:
        return [entry for section in self.sections for entry in section.entries]

    def experience_ids(self) -> list[str]:
        return [entry.experience_id for entry in self.entries()]

    def content_texts(self) -> list[str]:
        texts: list[str] = []
        if self.summary and self.summary.text.strip():
            texts.append(self.summary.text)
        for section in self.sections:
            for entry in section.entries:
                texts.extend(
                    [
                        entry.title,
                        entry.organization,
                        *(bullet.text for bullet in entry.bullets),
                    ]
                )
            texts.extend(line.text for line in section.skill_lines)
        return texts


class LlmBullet(BaseModel):
    text: str
    source_bullet_ids: list[str] = Field(default_factory=list)


class LlmEntry(BaseModel):
    experience_id: str
    bullets: list[LlmBullet] = Field(default_factory=list)


class LlmSection(BaseModel):
    name: SectionName
    entries: list[LlmEntry] = Field(default_factory=list)
    skill_lines: list[TracedText] = Field(default_factory=list)


class LlmOutput(BaseModel):
    """Untrusted model payload. Identity fields are not accepted from the LLM."""

    selected_experience_ids: list[str] = Field(default_factory=list)
    selection_rationale: str = ""
    summary: TracedText | None = None
    sections: list[LlmSection] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    code: str
    message: str
    path: str | None = None


class ValidationResult(BaseModel):
    """Structural checks only. Citations do not prove semantic faithfulness."""

    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    semantic_faithfulness: Literal["not_assessed"] = "not_assessed"
    semantic_faithfulness_note: str = (
        "Source citations record provenance. They do not guarantee that rewritten "
        "text is factually faithful to the source. A human must judge accuracy."
    )

    @property
    def passed(self) -> bool:
        return not self.errors


class ConstraintPreflightResult(BaseModel):
    """Impossible or contradictory constraints detected before generation."""

    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors


class TailoringSession(BaseModel):
    session_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    mode: LlmMode
    mock_scenario: MockScenario | None = None
    model: str
    status: SessionStatus = "draft"
    job: JobDescription
    llm_output: LlmOutput | None = None
    draft: ResumeDraft | None = None
    validation: ValidationResult | None = None
    approved_at: str | None = None

    @model_validator(mode="after")
    def _approval_requires_passing_validation(self) -> TailoringSession:
        if self.status == "approved":
            if self.validation is None or not self.validation.passed:
                raise ValueError("Approved sessions must have a passing validation result")
            if not self.approved_at:
                raise ValueError("Approved sessions must record approved_at")
        return self


def _unique_labels(values: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values:
        label = value.strip()
        if not label:
            continue
        key = normalize_label(label)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(label)
    return cleaned
