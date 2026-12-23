"""Deterministic constraint preflight and draft validation.

These checks inspect repository records, constraints, preferences, and the
resume draft. They do not call an LLM, the network, or Streamlit.

Structural validation confirms IDs, identity fields, required items, and
length limits. It does not assess whether rewritten text is a faithful
paraphrase of the cited sources.

A numerical-claim heuristic may warn when a generated bullet contains a
number that does not appear in its cited source bullets. That check cannot
establish semantic faithfulness and may flag equivalent representations
such as 2 million versus 2,000,000.
"""

from __future__ import annotations

import re

from resume_tailor.models import (
    ConstraintPreflightResult,
    Constraints,
    DraftEntry,
    Experience,
    ExperienceRepository,
    Preferences,
    ResumeDraft,
    TailoringSession,
    TracedText,
    ValidationIssue,
    ValidationResult,
    utc_now_iso,
)

SECTION_EXPERIENCE_TYPES: dict[str, str] = {
    "experience": "work",
    "projects": "project",
    "skills": "skill",
    "education": "education",
    "certifications": "certification",
}

IDENTITY_FIELDS = ("title", "organization", "location", "start", "end")
NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")


class ApprovalError(Exception):
    """Raised when a session cannot be approved."""


def preflight_constraints(
    repository: ExperienceRepository,
    constraints: Constraints,
) -> ConstraintPreflightResult:
    """Detect contradictory or impossible constraints before generation."""

    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    known_ids = set(repository.by_id())
    required = list(constraints.required_experience_ids)
    forbidden = list(constraints.forbidden_experience_ids)
    required_set = set(required)
    forbidden_set = set(forbidden)

    overlap = sorted(required_set & forbidden_set)
    for experience_id in overlap:
        errors.append(
            _issue(
                "contradictory_experience_constraint",
                (
                    f"Experience '{experience_id}' is both required and forbidden. "
                    "Remove it from one of those lists."
                ),
                path="constraints.required_experience_ids",
            )
        )

    for experience_id in required:
        if experience_id not in known_ids:
            errors.append(
                _issue(
                    "unknown_required_experience",
                    (
                        f"Required experience '{experience_id}' is not in the repository. "
                        "Add that experience or remove it from required_experience_ids."
                    ),
                    path="constraints.required_experience_ids",
                )
            )

    for experience_id in forbidden:
        if experience_id not in known_ids:
            errors.append(
                _issue(
                    "unknown_forbidden_experience",
                    (
                        f"Forbidden experience '{experience_id}' is not in the repository. "
                        "Remove it from forbidden_experience_ids or add the experience."
                    ),
                    path="constraints.forbidden_experience_ids",
                )
            )

    eligible = [
        experience
        for experience in repository.experiences
        if experience.id not in forbidden_set
    ]
    eligible_text = _repository_support_text(eligible)

    for skill in constraints.required_skills:
        if not _skill_in_text(skill, eligible_text):
            errors.append(
                _issue(
                    "unsupported_required_skill",
                    (
                        f"Required skill '{skill}' does not appear in any eligible "
                        "repository experience. Add the skill to the repository, "
                        "or remove it from required_skills."
                    ),
                    path="constraints.required_skills",
                )
            )

    if not repository.experiences and (
        constraints.required_experience_ids
        or constraints.required_skills
        or constraints.required_sections
    ):
        errors.append(
            _issue(
                "empty_repository",
                "The experience repository is empty, so mandatory constraints cannot be satisfied.",
                path="experiences",
            )
        )

    if repository.experiences and not eligible and (
        constraints.required_sections or constraints.required_skills or required
    ):
        errors.append(
            _issue(
                "all_experiences_forbidden",
                "Every repository experience is forbidden, so a resume cannot be generated.",
                path="constraints.forbidden_experience_ids",
            )
        )

    eligible_types = {experience.type for experience in eligible}
    for section_name in constraints.required_sections:
        expected_type = SECTION_EXPERIENCE_TYPES.get(section_name)
        if expected_type and expected_type not in eligible_types:
            errors.append(
                _issue(
                    "required_section_unsupported",
                    (
                        f"Required section '{section_name}' needs at least one eligible "
                        f"experience of type '{expected_type}'."
                    ),
                    path="constraints.required_sections",
                )
            )

    required_known = [
        repository.by_id()[experience_id]
        for experience_id in required
        if experience_id in known_ids and experience_id not in forbidden_set
    ]
    if constraints.require_source_ids:
        min_bullets = sum(1 for experience in required_known if experience.bullets)
        if min_bullets > constraints.max_total_bullets:
            errors.append(
                _issue(
                    "bullet_limit_below_required_experiences",
                    (
                        f"max_total_bullets is {constraints.max_total_bullets}, but "
                        f"{min_bullets} required experiences each need at least one "
                        "cited bullet. Raise the bullet limit or reduce required experiences."
                    ),
                    path="constraints.max_total_bullets",
                )
            )

    if "summary" in constraints.required_sections and constraints.max_summary_chars < 1:
        errors.append(
            _issue(
                "summary_limit_impossible",
                "A summary is required, but max_summary_chars is too small.",
                path="constraints.max_summary_chars",
            )
        )

    unused_forbidden = [
        experience_id
        for experience_id in forbidden
        if experience_id in known_ids and experience_id not in required_set
    ]
    if unused_forbidden and len(unused_forbidden) == len(repository.experiences) - len(required_known):
        warnings.append(
            _issue(
                "narrow_eligible_repository",
                "Forbidden IDs leave only the required experiences eligible for generation.",
                path="constraints.forbidden_experience_ids",
            )
        )

    return ConstraintPreflightResult(errors=errors, warnings=warnings)


def validate_draft(
    draft: ResumeDraft,
    repository: ExperienceRepository,
    constraints: Constraints,
    preferences: Preferences | None = None,
) -> ValidationResult:
    """Validate a resume draft against the repository and mandatory constraints."""

    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    experiences = repository.by_id()
    bullets = repository.bullets_by_id()
    entries = draft.entries()
    entry_ids = [entry.experience_id for entry in entries]

    _check_required_and_forbidden_entries(entry_ids, constraints, errors)
    _check_required_skills(draft, constraints, errors)
    _check_required_sections(draft, constraints, errors)
    _check_length_limits(draft, constraints, errors)
    _check_duplicate_entries(entry_ids, errors)

    for section_index, section in enumerate(draft.sections):
        for entry_index, entry in enumerate(section.entries):
            path = f"sections[{section_index}].entries[{entry_index}]"
            _check_entry(
                entry=entry,
                path=path,
                experiences=experiences,
                bullets=bullets,
                constraints=constraints,
                errors=errors,
                warnings=warnings,
            )
        for line_index, line in enumerate(section.skill_lines):
            path = f"sections[{section_index}].skill_lines[{line_index}]"
            _check_traced_text(
                traced=line,
                path=path,
                experiences=experiences,
                bullets=bullets,
                constraints=constraints,
                errors=errors,
                require_sources=constraints.require_source_ids,
            )

    if draft.summary is not None:
        _check_traced_text(
            traced=draft.summary,
            path="summary",
            experiences=experiences,
            bullets=bullets,
            constraints=constraints,
            errors=errors,
            require_sources=constraints.require_source_ids,
        )

    if preferences is not None:
        _check_preferences(draft, preferences, warnings)

    return ValidationResult(errors=errors, warnings=warnings)


def approve_session(
    session: TailoringSession,
    repository: ExperienceRepository,
    constraints: Constraints,
    preferences: Preferences | None = None,
) -> TailoringSession:
    """Re-validate the current draft and approve only when structural checks pass."""

    if session.draft is None:
        raise ApprovalError("Cannot approve a session that has no draft.")

    result = validate_draft(session.draft, repository, constraints, preferences)
    session.validation = result
    if not result.passed:
        session.status = "needs_revision"
        session.approved_at = None
        raise ApprovalError(
            "Approval blocked: the draft failed structural validation. "
            + "; ".join(issue.message for issue in result.errors)
        )

    session.status = "approved"
    session.approved_at = utc_now_iso()
    session.updated_at = session.approved_at
    return session


def _check_required_and_forbidden_entries(
    entry_ids: list[str],
    constraints: Constraints,
    errors: list[ValidationIssue],
) -> None:
    present = set(entry_ids)
    for experience_id in constraints.required_experience_ids:
        if experience_id not in present:
            errors.append(
                _issue(
                    "missing_required_experience",
                    (
                        f"Required experience '{experience_id}' is missing from resume "
                        "entries. Add an entry for that experience; listing it only in "
                        "selected IDs is not enough."
                    ),
                    path="draft.entries",
                )
            )
    for experience_id in constraints.forbidden_experience_ids:
        if experience_id in present:
            errors.append(
                _issue(
                    "forbidden_experience_present",
                    (
                        f"Forbidden experience '{experience_id}' appears in resume entries. "
                        "Remove that entry."
                    ),
                    path="draft.entries",
                )
            )


def _check_required_skills(
    draft: ResumeDraft,
    constraints: Constraints,
    errors: list[ValidationIssue],
) -> None:
    content = "\n".join(draft.content_texts())
    for skill in constraints.required_skills:
        if not _skill_in_text(skill, content):
            errors.append(
                _issue(
                    "missing_required_skill",
                    (
                        f"Required skill '{skill}' does not appear in the generated resume "
                        "content. Add it to a summary, bullet, skill line, or other visible "
                        "resume text. Source labels alone do not satisfy this check."
                    ),
                    path="draft.content",
                )
            )


def _check_required_sections(
    draft: ResumeDraft,
    constraints: Constraints,
    errors: list[ValidationIssue],
) -> None:
    sections = {section.name: section for section in draft.sections}
    for section_name in constraints.required_sections:
        if section_name == "summary":
            if draft.summary is None or not draft.summary.text.strip():
                errors.append(
                    _issue(
                        "missing_required_section",
                        "Required section 'summary' is missing or empty.",
                        path="summary",
                    )
                )
            continue

        section = sections.get(section_name)
        if section is None or not _section_has_content(section_name, section.entries, section.skill_lines):
            errors.append(
                _issue(
                    "missing_required_section",
                    f"Required section '{section_name}' is missing or empty.",
                    path=f"sections.{section_name}",
                )
            )


def _check_length_limits(
    draft: ResumeDraft,
    constraints: Constraints,
    errors: list[ValidationIssue],
) -> None:
    bullets = [bullet for entry in draft.entries() for bullet in entry.bullets]
    if len(bullets) > constraints.max_total_bullets:
        errors.append(
            _issue(
                "too_many_bullets",
                (
                    f"Draft has {len(bullets)} bullets; the limit is "
                    f"{constraints.max_total_bullets}."
                ),
                path="draft.bullets",
            )
        )

    if draft.summary and len(draft.summary.text) > constraints.max_summary_chars:
        errors.append(
            _issue(
                "summary_too_long",
                (
                    f"Summary is {len(draft.summary.text)} characters; the limit is "
                    f"{constraints.max_summary_chars}."
                ),
                path="summary.text",
            )
        )

    for entry_index, entry in enumerate(draft.entries()):
        for bullet_index, bullet in enumerate(entry.bullets):
            path = f"entries[{entry_index}].bullets[{bullet_index}]"
            if not bullet.text.strip():
                errors.append(
                    _issue("empty_bullet", "Bullet text is empty.", path=path)
                )
            elif len(bullet.text) > constraints.max_bullet_chars:
                errors.append(
                    _issue(
                        "bullet_too_long",
                        (
                            f"Bullet is {len(bullet.text)} characters; the limit is "
                            f"{constraints.max_bullet_chars}."
                        ),
                        path=path,
                    )
                )


def _check_duplicate_entries(entry_ids: list[str], errors: list[ValidationIssue]) -> None:
    seen: set[str] = set()
    for experience_id in entry_ids:
        if experience_id in seen:
            errors.append(
                _issue(
                    "duplicate_experience_entry",
                    f"Experience '{experience_id}' appears more than once in the resume.",
                    path="draft.entries",
                )
            )
        seen.add(experience_id)


def _check_entry(
    entry: DraftEntry,
    path: str,
    experiences: dict[str, Experience],
    bullets: dict[str, tuple[Experience, object]],
    constraints: Constraints,
    errors: list[ValidationIssue],
    warnings: list[ValidationIssue],
) -> None:
    source = experiences.get(entry.experience_id)
    if source is None:
        errors.append(
            _issue(
                "unknown_experience_id",
                (
                    f"Experience ID '{entry.experience_id}' is not in the repository. "
                    "Use an existing experience ID."
                ),
                path=f"{path}.experience_id",
            )
        )
    elif constraints.lock_identity_fields:
        for field_name in IDENTITY_FIELDS:
            draft_value = getattr(entry, field_name)
            source_value = getattr(source, field_name)
            if draft_value != source_value:
                errors.append(
                    _issue(
                        "identity_field_mismatch",
                        (
                            f"Identity field '{field_name}' is '{draft_value}', but the "
                            f"repository record for '{entry.experience_id}' has "
                            f"'{source_value}'. Restore the repository value."
                        ),
                        path=f"{path}.{field_name}",
                    )
                )

    if constraints.require_source_ids and source is not None and source.bullets and not entry.bullets:
        errors.append(
            _issue(
                "missing_entry_bullets",
                (
                    f"Experience '{entry.experience_id}' has source bullets, but the resume "
                    "entry has none. Add at least one cited bullet."
                ),
                path=f"{path}.bullets",
            )
        )

    for bullet_index, bullet in enumerate(entry.bullets):
        bullet_path = f"{path}.bullets[{bullet_index}]"
        if constraints.require_source_ids and not bullet.source_bullet_ids:
            errors.append(
                _issue(
                    "missing_source_ids",
                    "Bullet has no source_bullet_ids. Cite at least one source bullet.",
                    path=f"{bullet_path}.source_bullet_ids",
                )
            )
        for source_bullet_id in bullet.source_bullet_ids:
            _check_source_bullet(
                source_bullet_id=source_bullet_id,
                expected_experience_id=entry.experience_id,
                path=f"{bullet_path}.source_bullet_ids",
                bullets=bullets,
                errors=errors,
            )
        _check_unsupported_numbers(
            generated_text=bullet.text,
            source_bullet_ids=bullet.source_bullet_ids,
            path=bullet_path,
            bullets=bullets,
            warnings=warnings,
        )


def _check_traced_text(
    traced: TracedText,
    path: str,
    experiences: dict[str, Experience],
    bullets: dict[str, tuple[Experience, object]],
    constraints: Constraints,
    errors: list[ValidationIssue],
    require_sources: bool,
) -> None:
    if not traced.text.strip():
        errors.append(_issue("empty_traced_text", "Text is empty.", path=f"{path}.text"))

    if require_sources and not traced.source_experience_ids and not traced.source_bullet_ids:
        errors.append(
            _issue(
                "missing_source_ids",
                "Text has no source experience or bullet IDs.",
                path=path,
            )
        )

    for experience_id in traced.source_experience_ids:
        if experience_id not in experiences:
            errors.append(
                _issue(
                    "unknown_experience_id",
                    f"Experience ID '{experience_id}' is not in the repository.",
                    path=f"{path}.source_experience_ids",
                )
            )
        elif experience_id in constraints.forbidden_experience_ids:
            errors.append(
                _issue(
                    "forbidden_experience_present",
                    f"Forbidden experience '{experience_id}' is cited as a source.",
                    path=f"{path}.source_experience_ids",
                )
            )

    allowed_experiences = set(traced.source_experience_ids)
    for source_bullet_id in traced.source_bullet_ids:
        located = bullets.get(source_bullet_id)
        if located is None:
            errors.append(
                _issue(
                    "unknown_source_bullet_id",
                    f"Source bullet ID '{source_bullet_id}' is not in the repository.",
                    path=f"{path}.source_bullet_ids",
                )
            )
            continue
        owner, _bullet = located
        if allowed_experiences and owner.id not in allowed_experiences:
            errors.append(
                _issue(
                    "source_bullet_wrong_experience",
                    (
                        f"Source bullet '{source_bullet_id}' belongs to '{owner.id}', "
                        "which is not listed in source_experience_ids."
                    ),
                    path=f"{path}.source_bullet_ids",
                )
            )
        if owner.id in constraints.forbidden_experience_ids:
            errors.append(
                _issue(
                    "forbidden_experience_present",
                    (
                        f"Source bullet '{source_bullet_id}' belongs to forbidden "
                        f"experience '{owner.id}'."
                    ),
                    path=f"{path}.source_bullet_ids",
                )
            )


def _check_source_bullet(
    source_bullet_id: str,
    expected_experience_id: str,
    path: str,
    bullets: dict[str, tuple[Experience, object]],
    errors: list[ValidationIssue],
) -> None:
    located = bullets.get(source_bullet_id)
    if located is None:
        errors.append(
            _issue(
                "unknown_source_bullet_id",
                (
                    f"Source bullet ID '{source_bullet_id}' is not in the repository. "
                    "Cite an existing bullet ID."
                ),
                path=path,
            )
        )
        return

    owner, _bullet = located
    if owner.id != expected_experience_id:
        errors.append(
            _issue(
                "source_bullet_wrong_experience",
                (
                    f"Source bullet '{source_bullet_id}' belongs to experience "
                    f"'{owner.id}', not '{expected_experience_id}'."
                ),
                path=path,
            )
        )


def _check_preferences(
    draft: ResumeDraft,
    preferences: Preferences,
    warnings: list[ValidationIssue],
) -> None:
    if preferences.include_summary and (draft.summary is None or not draft.summary.text.strip()):
        warnings.append(
            _issue(
                "preferred_summary_missing",
                "Preferences request a summary, but the draft has none.",
                path="summary",
            )
        )

    actual_order = [section.name for section in draft.sections]
    preferred = [name for name in preferences.section_order if name != "summary"]
    actual_without_summary = [name for name in actual_order if name != "summary"]
    preferred_present = [name for name in preferred if name in actual_without_summary]
    actual_preferred = [name for name in actual_without_summary if name in preferred]
    if preferred_present and actual_preferred != preferred_present:
        warnings.append(
            _issue(
                "section_order_differs",
                (
                    "Section order differs from preferences: "
                    f"expected {preferred_present}, found {actual_preferred}."
                ),
                path="sections",
            )
        )


def _section_has_content(section_name: str, entries: list[DraftEntry], skill_lines: list[TracedText]) -> bool:
    if section_name == "skills":
        return bool(entries) or any(line.text.strip() for line in skill_lines)
    return bool(entries)


def _repository_support_text(experiences: list[Experience]) -> str:
    parts: list[str] = []
    for experience in experiences:
        parts.extend(
            [
                experience.title,
                experience.organization,
                *experience.labels,
                *(bullet.text for bullet in experience.bullets),
                *(label for bullet in experience.bullets for label in bullet.labels),
            ]
        )
    return "\n".join(parts)


def _check_unsupported_numbers(
    generated_text: str,
    source_bullet_ids: list[str],
    path: str,
    bullets: dict[str, tuple[Experience, object]],
    warnings: list[ValidationIssue],
) -> None:
    generated_numbers = _extract_numbers(generated_text)
    if not generated_numbers:
        return

    source_numbers: set[str] = set()
    for source_bullet_id in source_bullet_ids:
        located = bullets.get(source_bullet_id)
        if located is None:
            continue
        _owner, source_bullet = located
        source_numbers.update(_extract_numbers(source_bullet.text))

    unmatched = [number for number in generated_numbers if number not in source_numbers]
    if not unmatched:
        return

    unique_unmatched = list(dict.fromkeys(unmatched))
    warnings.append(
        _issue(
            "potential_unsupported_number",
            (
                "Generated bullet contains numerical values not found in the cited "
                f"source bullets: {', '.join(unique_unmatched)}. This heuristic cannot "
                "establish semantic faithfulness and may flag equivalent numerical "
                "representations."
            ),
            path=path,
        )
    )


def _extract_numbers(text: str) -> list[str]:
    normalized = text.lower().replace(",", "")
    return NUMBER_PATTERN.findall(normalized)


def _skill_in_text(skill: str, text: str) -> bool:
    needle = skill.strip()
    if not needle or not text:
        return False
    pattern = r"(?<!\w)" + re.escape(needle) + r"(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _issue(code: str, message: str, path: str | None = None) -> ValidationIssue:
    return ValidationIssue(code=code, message=message, path=path)
