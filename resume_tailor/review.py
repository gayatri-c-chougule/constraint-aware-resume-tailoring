"""Draft correction helpers. Validation stays in resume_tailor.validate."""

from __future__ import annotations

from resume_tailor.models import (
    Constraints,
    DraftBullet,
    DraftEntry,
    DraftSection,
    Experience,
    ExperienceRepository,
    Preferences,
    ResumeDraft,
    TailoringSession,
    TracedText,
    ValidationIssue,
    ValidationResult,
)
from resume_tailor.validate import validate_draft

TYPE_TO_SECTION = {
    "work": "experience",
    "project": "projects",
    "education": "education",
    "certification": "certifications",
    "skill": "skills",
}


class SourceReference:
    def __init__(
        self,
        source_bullet_id: str,
        status: str,
        source_text: str | None = None,
        owner_experience_id: str | None = None,
    ) -> None:
        self.source_bullet_id = source_bullet_id
        self.status = status
        self.source_text = source_text
        self.owner_experience_id = owner_experience_id


def describe_source_references(
    source_bullet_ids: list[str],
    repository: ExperienceRepository,
    expected_experience_id: str | None = None,
) -> list[SourceReference]:
    """Describe each cited source bullet, including missing or invalid IDs."""

    if not source_bullet_ids:
        return [SourceReference("", "missing")]

    bullets = repository.bullets_by_id()
    references: list[SourceReference] = []
    for source_bullet_id in source_bullet_ids:
        located = bullets.get(source_bullet_id)
        if located is None:
            references.append(SourceReference(source_bullet_id, "invalid"))
            continue
        owner, bullet = located
        if expected_experience_id and owner.id != expected_experience_id:
            references.append(
                SourceReference(
                    source_bullet_id,
                    "wrong_experience",
                    source_text=bullet.text,
                    owner_experience_id=owner.id,
                )
            )
            continue
        references.append(
            SourceReference(
                source_bullet_id,
                "ok",
                source_text=bullet.text,
                owner_experience_id=owner.id,
            )
        )
    return references


def missing_required_experience_ids(
    draft: ResumeDraft, constraints: Constraints
) -> list[str]:
    present = set(draft.experience_ids())
    return [
        experience_id
        for experience_id in constraints.required_experience_ids
        if experience_id not in present
    ]


class ExperienceInclusionItem:
    def __init__(
        self,
        experience_id: str,
        title: str,
        organization: str,
        included: bool,
        category: str,
    ) -> None:
        self.experience_id = experience_id
        self.title = title
        self.organization = organization
        self.included = included
        self.category = category


class ExperienceInclusionReport:
    def __init__(
        self,
        included: list[ExperienceInclusionItem],
        excluded: list[ExperienceInclusionItem],
        missing_mandatory_errors: list[ValidationIssue],
    ) -> None:
        self.included = included
        self.excluded = excluded
        self.missing_mandatory_errors = missing_mandatory_errors


def experience_inclusion_report(
    draft: ResumeDraft,
    repository: ExperienceRepository,
    constraints: Constraints,
    validation: ValidationResult | None = None,
) -> ExperienceInclusionReport:
    """Compare repository experiences with draft entry IDs."""

    present = set(draft.experience_ids())
    required = set(constraints.required_experience_ids)
    forbidden = set(constraints.forbidden_experience_ids)
    included: list[ExperienceInclusionItem] = []
    excluded: list[ExperienceInclusionItem] = []

    for experience in repository.experiences:
        if experience.id in required:
            category = "mandatory"
        elif experience.id in forbidden:
            category = "forbidden"
        else:
            category = "optional"
        item = ExperienceInclusionItem(
            experience_id=experience.id,
            title=experience.title,
            organization=experience.organization,
            included=experience.id in present,
            category=category,
        )
        if item.included:
            included.append(item)
        else:
            excluded.append(item)

    missing_mandatory_errors: list[ValidationIssue] = []
    if validation is not None:
        missing_mandatory_errors = [
            issue
            for issue in validation.errors
            if issue.code == "missing_required_experience"
        ]

    return ExperienceInclusionReport(
        included=included,
        excluded=excluded,
        missing_mandatory_errors=missing_mandatory_errors,
    )


def update_bullet_text(
    draft: ResumeDraft,
    section_index: int,
    entry_index: int,
    bullet_index: int,
    text: str,
) -> ResumeDraft:
    updated = draft.model_copy(deep=True)
    updated.sections[section_index].entries[entry_index].bullets[bullet_index].text = text
    return updated


def restore_experience(draft: ResumeDraft, experience: Experience) -> ResumeDraft:
    """Insert a repository experience with original bullets and source IDs."""

    if experience.id in draft.experience_ids():
        return draft.model_copy(deep=True)

    updated = draft.model_copy(deep=True)
    section_name = TYPE_TO_SECTION[experience.type]
    section = next((item for item in updated.sections if item.name == section_name), None)
    if section is None:
        section = DraftSection(name=section_name)  # type: ignore[arg-type]
        updated.sections.append(section)

    if experience.type == "skill":
        bullet_ids = [bullet.id for bullet in experience.bullets]
        text = ", ".join(bullet.text for bullet in experience.bullets) or experience.title
        section.skill_lines.append(
            TracedText(
                text=text,
                source_experience_ids=[experience.id],
                source_bullet_ids=bullet_ids,
            )
        )
        return updated

    section.entries.append(
        DraftEntry(
            experience_id=experience.id,
            title=experience.title,
            organization=experience.organization,
            location=experience.location,
            start=experience.start,
            end=experience.end,
            bullets=[
                DraftBullet(text=bullet.text, source_bullet_ids=[bullet.id])
                for bullet in experience.bullets
            ],
        )
    )
    return updated


def apply_draft_update(
    session: TailoringSession,
    draft: ResumeDraft,
    repository: ExperienceRepository,
    constraints: Constraints,
    preferences: Preferences | None = None,
) -> TailoringSession:
    """Save a corrected draft, revalidate, and clear any previous approval."""

    session.draft = draft
    session.validation = validate_draft(draft, repository, constraints, preferences)
    session.approved_at = None
    session.status = "draft" if session.validation.passed else "needs_revision"
    return session
