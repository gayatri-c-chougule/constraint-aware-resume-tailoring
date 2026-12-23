"""Minimal Streamlit interface for repository, constraints, and generation."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st
from pydantic import ValidationError

from resume_tailor.config import load_settings
from resume_tailor.generate import GenerationResult, generate_resume
from resume_tailor.llm import build_client
from resume_tailor.models import (
    Bullet,
    Constraints,
    Experience,
    ExperienceRepository,
    JobDescription,
    Preferences,
    ResumeDraft,
    TailoringSession,
    ValidationIssue,
    new_id,
)
from resume_tailor.render import render_markdown
from resume_tailor.review import (
    apply_draft_update,
    describe_source_references,
    experience_inclusion_report,
    missing_required_experience_ids,
    restore_experience,
    update_bullet_text,
)
from resume_tailor.validate import ApprovalError, approve_session
from resume_tailor.storage import (
    StorageError,
    ensure_runtime_data,
    load_constraints,
    load_experiences,
    load_preferences,
    replace_runtime_with_samples,
    save_constraints,
    save_experiences,
    save_preferences,
    save_session,
)

EXPERIENCE_TYPES = ["work", "project", "education", "certification", "skill"]
SECTION_NAMES = ["summary", "experience", "projects", "skills", "education", "certifications"]
TONES = ["concise", "formal", "direct"]
TARGET_LENGTHS = ["one_page", "two_pages"]
DATE_FORMATS = ["MMM YYYY", "YYYY-MM", "MM/YYYY"]


def main() -> None:
    st.set_page_config(page_title="Resume Tailoring", layout="wide")
    st.title("Constraint-aware resume tailoring")
    st.caption(
        "Maintain experiences and constraints, then generate a draft. "
        "Structural validation does not prove semantic faithfulness."
    )
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)

    try:
        ensure_runtime_data()
        repository = load_experiences()
        constraints = load_constraints()
        preferences = load_preferences()
    except StorageError as exc:
        st.error(f"Could not load stored data: {exc}")
        return

    section = st.radio(
        "Section",
        [
            "Experience Repository",
            "Constraints and Preferences",
            "Generate Resume",
            "Review and Export",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="active_section",
    )
    if section == "Experience Repository":
        render_repository(repository)
    elif section == "Constraints and Preferences":
        render_settings(repository, constraints, preferences)
    elif section == "Generate Resume":
        render_generate(repository, constraints, preferences)
    else:
        render_review(repository, constraints, preferences)


def render_repository(repository: ExperienceRepository) -> None:
    st.subheader("Experience repository")
    st.write("Each experience has a stable ID and user-defined labels.")

    if st.button("Load synthetic sample data"):
        replace_runtime_with_samples()
        st.session_state["flash"] = (
            "Synthetic sample experiences, constraints, and preferences were loaded."
        )
        st.rerun()

    if not repository.experiences:
        st.info("No experiences stored yet. Add one below or load the synthetic sample data.")
    else:
        for experience in repository.experiences:
            labels = ", ".join(experience.labels) or "none"
            st.markdown(
                f"**{experience.title}** · {experience.organization}  \n"
                f"`{experience.id}` · {experience.type} · labels: {labels}"
            )
            for bullet in experience.bullets:
                st.write(f"- {bullet.text} (`{bullet.id}`)")

    st.divider()
    options = ["Add new experience"] + [
        _experience_label(experience) for experience in repository.experiences
    ]
    choice = st.selectbox("Add or edit", options)
    selected = None
    if choice != "Add new experience":
        selected = next(
            experience
            for experience in repository.experiences
            if _experience_label(experience) == choice
        )
    _render_experience_form(repository, selected)


def render_settings(
    repository: ExperienceRepository,
    constraints: Constraints,
    preferences: Preferences,
) -> None:
    st.subheader("Constraints and preferences")
    st.write("Mandatory constraints block generation or approval. Preferences are guidance.")

    experience_ids = [experience.id for experience in repository.experiences]
    labels = {experience.id: _experience_label(experience) for experience in repository.experiences}

    with st.form("settings_form"):
        required_ids = st.multiselect(
            "Mandatory experiences",
            options=experience_ids,
            default=[item for item in constraints.required_experience_ids if item in experience_ids],
            format_func=lambda item: labels.get(item, item),
        )
        forbidden_ids = st.multiselect(
            "Forbidden experiences",
            options=experience_ids,
            default=[item for item in constraints.forbidden_experience_ids if item in experience_ids],
            format_func=lambda item: labels.get(item, item),
        )
        required_skills = st.text_input(
            "Mandatory skills (comma-separated)",
            value=", ".join(constraints.required_skills),
        )
        required_sections = st.multiselect(
            "Required resume sections",
            options=SECTION_NAMES,
            default=list(constraints.required_sections),
        )
        max_total_bullets = st.number_input(
            "Maximum total bullets",
            min_value=1,
            value=constraints.max_total_bullets,
            step=1,
        )
        max_bullet_chars = st.number_input(
            "Maximum characters per bullet",
            min_value=1,
            value=constraints.max_bullet_chars,
            step=1,
        )
        max_summary_chars = st.number_input(
            "Maximum summary characters",
            min_value=1,
            value=constraints.max_summary_chars,
            step=1,
        )
        require_source_ids = st.checkbox(
            "Require source IDs on generated text",
            value=constraints.require_source_ids,
        )
        lock_identity_fields = st.checkbox(
            "Lock identity fields to repository records",
            value=constraints.lock_identity_fields,
        )

        st.markdown("**Presentation preferences**")
        tone = st.selectbox(
            "Tone",
            options=TONES,
            index=TONES.index(preferences.tone) if preferences.tone in TONES else 0,
        )
        include_summary = st.checkbox("Include summary", value=preferences.include_summary)
        section_order = st.multiselect(
            "Preferred section order",
            options=SECTION_NAMES,
            default=[name for name in preferences.section_order if name in SECTION_NAMES],
        )
        date_format = st.selectbox(
            "Date format",
            options=DATE_FORMATS,
            index=DATE_FORMATS.index(preferences.date_format)
            if preferences.date_format in DATE_FORMATS
            else 0,
        )
        target_length = st.selectbox(
            "Target length",
            options=TARGET_LENGTHS,
            index=TARGET_LENGTHS.index(preferences.target_length)
            if preferences.target_length in TARGET_LENGTHS
            else 0,
        )
        submitted = st.form_submit_button("Save constraints and preferences")

    if not submitted:
        return

    try:
        new_constraints = Constraints(
            max_total_bullets=int(max_total_bullets),
            max_bullet_chars=int(max_bullet_chars),
            max_summary_chars=int(max_summary_chars),
            required_experience_ids=required_ids,
            forbidden_experience_ids=forbidden_ids,
            required_skills=_split_csv(required_skills),
            required_sections=required_sections,
            require_source_ids=require_source_ids,
            lock_identity_fields=lock_identity_fields,
        )
        new_preferences = Preferences(
            tone=tone,
            include_summary=include_summary,
            section_order=section_order or list(preferences.section_order),
            date_format=date_format,
            target_length=target_length,
        )
    except ValidationError as exc:
        st.error(f"Settings are invalid: {exc}")
        return

    save_constraints(new_constraints)
    save_preferences(new_preferences)
    st.session_state["flash"] = "Constraints and preferences saved."
    st.rerun()


def render_generate(
    repository: ExperienceRepository,
    constraints: Constraints,
    preferences: Preferences,
) -> None:
    st.subheader("Generate resume")
    settings = load_settings()

    mode = st.radio("Generation mode", options=["mock", "live"], horizontal=True)
    scenario = "success"
    if mode == "mock":
        scenario = st.radio(
            "Mock scenario",
            options=["success", "missing_required_experience"],
            format_func=lambda value: (
                "Successful generation"
                if value == "success"
                else "Deliberately invalid: omit a mandatory experience"
            ),
            horizontal=True,
        )
        st.info(
            "SIMULATED GENERATION: mock mode runs locally and does not call an LLM API."
        )
    elif settings.openai_api_key:
        st.write(f"Live model: `{settings.openai_model}`")
    else:
        st.warning("Live mode requires OPENAI_API_KEY in the environment or `.env`.")

    with st.form("generate_form"):
        job_title = st.text_input("Job title", value="Backend Engineer")
        company = st.text_input("Company", value="")
        description = st.text_area(
            "Job description",
            height=180,
            value="Seeking a backend engineer with Python API experience.",
        )
        submitted = st.form_submit_button("Generate draft", type="primary")

    if submitted:
        if not description.strip():
            st.error("Enter a job description before generating.")
        else:
            job = JobDescription(
                title=job_title.strip(),
                company=company.strip(),
                description=description.strip(),
            )
            run_settings = replace(
                settings,
                llm_mode=mode,
                mock_scenario=scenario if mode == "mock" else "success",
            )
            client = build_client(
                run_settings, repository, constraints, preferences, job
            )
            result = generate_resume(
                repository, job, constraints, preferences, client
            )
            st.session_state["generation_result"] = result
            session = _persist_generation(job, result, scenario if mode == "mock" else None)
            st.session_state["current_session"] = session
            st.session_state["draft_revision"] = st.session_state.get("draft_revision", 0) + 1

    result = st.session_state.get("generation_result")
    if result is not None:
        _render_generation_result(result)
        if result.draft is not None:
            st.info("Open Review and Export to compare sources, correct the draft, approve, and download.")


def _render_experience_form(
    repository: ExperienceRepository, selected: Experience | None
) -> None:
    form_key = selected.id if selected else "new"
    st.markdown("**Experience details**")
    with st.form(f"experience_form_{form_key}"):
        experience_type = st.selectbox(
            "Type",
            options=EXPERIENCE_TYPES,
            index=EXPERIENCE_TYPES.index(selected.type) if selected else 0,
        )
        title = st.text_input("Title", value=selected.title if selected else "")
        organization = st.text_input(
            "Organization", value=selected.organization if selected else ""
        )
        location = st.text_input(
            "Location", value=selected.location or "" if selected else ""
        )
        start = st.text_input("Start (YYYY-MM)", value=selected.start or "" if selected else "")
        end = st.text_input("End (YYYY-MM)", value=selected.end or "" if selected else "")
        labels = st.text_input(
            "Labels (comma-separated)",
            value=", ".join(selected.labels) if selected else "",
        )
        bullets_text = st.text_area(
            "Bullets (one per line)",
            value="\n".join(bullet.text for bullet in selected.bullets) if selected else "",
            height=140,
        )
        notes = st.text_area("Private notes", value=selected.notes or "" if selected else "")
        saved = st.form_submit_button("Save experience")

    if not saved:
        return

    bullet_lines = [line.strip() for line in bullets_text.splitlines() if line.strip()]
    existing_bullets = selected.bullets if selected else []
    bullets = []
    for index, text in enumerate(bullet_lines):
        bullet_id = existing_bullets[index].id if index < len(existing_bullets) else new_id("bul")
        previous_labels = existing_bullets[index].labels if index < len(existing_bullets) else []
        bullets.append(Bullet(id=bullet_id, text=text, labels=previous_labels))

    try:
        experience = Experience(
            id=selected.id if selected else new_id("exp"),
            type=experience_type,
            labels=_split_csv(labels),
            title=title.strip(),
            organization=organization.strip(),
            location=location.strip() or None,
            start=start.strip() or None,
            end=end.strip() or None,
            bullets=bullets,
            notes=notes.strip() or None,
        )
        Experiences = [item for item in repository.experiences if item.id != experience.id]
        Experiences.append(experience)
        save_experiences(ExperienceRepository(experiences=Experiences))
    except (ValidationError, StorageError, ValueError) as exc:
        st.error(f"Could not save experience: {exc}")
        return

    st.session_state["flash"] = f"Saved experience `{experience.id}`."
    st.rerun()


def render_review(
    repository: ExperienceRepository,
    constraints: Constraints,
    preferences: Preferences,
) -> None:
    st.subheader("Review and export")
    session = st.session_state.get("current_session")
    if session is None or session.draft is None:
        st.info("Generate a draft first, then return here to review it.")
        return

    draft = session.draft
    st.write(f"Session status: `{session.status}`")
    if session.status == "approved":
        st.success("This draft is approved.")

    _render_inclusion_report(draft, repository, constraints, session.validation)

    missing_ids = missing_required_experience_ids(draft, constraints)
    if missing_ids:
        st.error("Mandatory experiences are missing from the draft.")
        for experience_id in missing_ids:
            experience = repository.by_id().get(experience_id)
            label = (
                _experience_label(experience)
                if experience is not None
                else experience_id
            )
            if experience is None:
                st.write(f"- `{experience_id}` is required but not in the repository.")
                continue
            if st.button(f"Restore {label}", key=f"restore_{experience_id}"):
                restored = restore_experience(draft, experience)
                session = apply_draft_update(
                    session, restored, repository, constraints, preferences
                )
                _store_session(session)
                st.session_state["draft_revision"] = st.session_state.get("draft_revision", 0) + 1
                st.session_state["flash"] = f"Restored `{experience_id}` from the repository."
                st.rerun()

    st.markdown("**Source comparison and bullet correction**")
    edited_texts: dict[tuple[int, int, int], str] = {}
    for section_index, section in enumerate(draft.sections):
        st.markdown(f"**{section.name.title()}**")
        for entry_index, entry in enumerate(section.entries):
            dates = " – ".join(part for part in [entry.start, entry.end or "Present"] if part)
            st.write(f"{entry.title}, {entry.organization} ({dates})")
            for bullet_index, bullet in enumerate(entry.bullets):
                edited_texts[(section_index, entry_index, bullet_index)] = st.text_area(
                    f"Generated bullet {bullet_index + 1}",
                    value=bullet.text,
                    key=(
                        f"bullet_{session.session_id}_"
                        f"{st.session_state.get('draft_revision', 0)}_"
                        f"{section_index}_{entry_index}_{bullet_index}"
                    ),
                )
                _render_source_comparison(
                    bullet.source_bullet_ids, repository, entry.experience_id
                )
        for line in section.skill_lines:
            st.write(line.text)
            _render_source_comparison(line.source_bullet_ids, repository)

    if draft.summary and draft.summary.text.strip():
        st.markdown("**Summary**")
        st.write(draft.summary.text)
        _render_source_comparison(draft.summary.source_bullet_ids, repository)

    if st.button("Save corrections"):
        updated = draft
        changed = False
        for (section_index, entry_index, bullet_index), text in edited_texts.items():
            current = updated.sections[section_index].entries[entry_index].bullets[bullet_index]
            if text != current.text:
                updated = update_bullet_text(
                    updated, section_index, entry_index, bullet_index, text
                )
                changed = True
        if not changed:
            st.info("No bullet text changes to save.")
        else:
            session = apply_draft_update(
                session, updated, repository, constraints, preferences
            )
            _store_session(session)
            st.session_state["draft_revision"] = st.session_state.get("draft_revision", 0) + 1
            st.session_state["flash"] = "Corrections saved and validation re-run."
            st.rerun()

    if session.validation is not None:
        if session.validation.passed:
            st.success("Structural validation passed.")
        else:
            st.error("Structural validation failed. Approval is blocked.")
        if session.validation.errors:
            _render_issues(session.validation.errors)
        if session.validation.warnings:
            st.warning("Validation warnings")
            _render_issues(session.validation.warnings)
        st.caption(session.validation.semantic_faithfulness_note)

    confirmed = st.checkbox(
        "I have reviewed the generated content for factual accuracy.",
        key=f"accuracy_confirmed_{st.session_state.get('draft_revision', 0)}",
    )
    can_approve = bool(session.validation and session.validation.passed and confirmed)
    if st.button("Approve draft", disabled=not can_approve):
        try:
            approved = approve_session(session, repository, constraints, preferences)
        except ApprovalError as exc:
            session.validation = session.validation
            _store_session(session)
            st.error(str(exc))
        else:
            _store_session(approved)
            st.session_state["flash"] = "Draft approved."
            st.rerun()

    if session.status == "approved" and session.draft is not None:
        markdown = render_markdown(session.draft)
        st.download_button(
            "Download Markdown",
            data=markdown,
            file_name="resume.md",
            mime="text/markdown",
        )
        st.markdown("**Export preview**")
        st.code(markdown, language="markdown")


def _render_inclusion_report(
    draft: ResumeDraft,
    repository: ExperienceRepository,
    constraints: Constraints,
    validation,
) -> None:
    report = experience_inclusion_report(draft, repository, constraints, validation)
    st.markdown("**Inclusion and omission**")
    st.write("Included experiences")
    if report.included:
        for item in report.included:
            st.write(f"- {item.title}, {item.organization} ({item.category})")
    else:
        st.write("- None")
    st.write("Excluded experiences")
    if report.excluded:
        for item in report.excluded:
            st.write(f"- {item.title}, {item.organization} ({item.category})")
    else:
        st.write("- None")
    if report.missing_mandatory_errors:
        st.error("Missing mandatory experiences")
        _render_issues(report.missing_mandatory_errors)


def _render_source_comparison(
    source_bullet_ids: list[str],
    repository: ExperienceRepository,
    expected_experience_id: str | None = None,
) -> None:
    references = describe_source_references(
        source_bullet_ids, repository, expected_experience_id
    )
    for reference in references:
        if reference.status == "ok":
            st.caption(f"Source `{reference.source_bullet_id}`: {reference.source_text}")
        elif reference.status == "missing":
            st.error("Missing source reference.")
        elif reference.status == "invalid":
            st.error(f"Invalid source reference: `{reference.source_bullet_id}`")
        else:
            st.error(
                f"Invalid source reference: `{reference.source_bullet_id}` belongs to "
                f"`{reference.owner_experience_id}`."
            )


def _store_session(session: TailoringSession) -> None:
    save_session(session)
    st.session_state["current_session"] = session


def _render_generation_result(result: GenerationResult) -> None:
    st.divider()
    st.markdown("**Generation result**")
    if result.simulated and result.notice:
        st.warning(result.notice)
    st.write(f"Mode: `{result.mode}` · Model: `{result.model}`")

    if result.preflight.errors:
        st.error("Preflight failed. Generation did not run.")
        _render_issues(result.preflight.errors)
    elif result.preflight.warnings:
        st.warning("Preflight warnings")
        _render_issues(result.preflight.warnings)

    if result.error_code:
        st.error(f"{result.error_code}: {result.error_message}")

    if result.llm_output and result.llm_output.selection_rationale:
        st.write(result.llm_output.selection_rationale)

    if result.draft is not None:
        st.markdown("**Draft**")
        _render_draft(result.draft)

    if result.validation is not None:
        if result.validation.passed:
            st.success("Structural validation passed.")
        else:
            st.error("Structural validation failed.")
        if result.validation.errors:
            _render_issues(result.validation.errors)
        if result.validation.warnings:
            st.warning("Validation warnings")
            _render_issues(result.validation.warnings)
        st.caption(result.validation.semantic_faithfulness_note)


def _render_draft(draft: ResumeDraft) -> None:
    if draft.summary and draft.summary.text.strip():
        st.markdown("**Summary**")
        st.write(draft.summary.text)
    for section in draft.sections:
        st.markdown(f"**{section.name.title()}**")
        for entry in section.entries:
            dates = " – ".join(part for part in [entry.start, entry.end or "Present"] if part)
            st.write(f"{entry.title}, {entry.organization} ({dates})")
            for bullet in entry.bullets:
                sources = ", ".join(bullet.source_bullet_ids) or "none"
                st.write(f"- {bullet.text}")
                st.caption(f"Sources: {sources}")
        for line in section.skill_lines:
            st.write(line.text)
            sources = ", ".join(line.source_bullet_ids) or "none"
            st.caption(f"Sources: {sources}")


def _render_issues(issues: list[ValidationIssue]) -> None:
    for issue in issues:
        location = f" ({issue.path})" if issue.path else ""
        st.write(f"- `{issue.code}`{location}: {issue.message}")


def _persist_generation(
    job: JobDescription, result: GenerationResult, mock_scenario: str | None
) -> TailoringSession:
    session = TailoringSession(
        session_id=new_id("ses"),
        mode=result.mode,  # type: ignore[arg-type]
        mock_scenario=mock_scenario,  # type: ignore[arg-type]
        model=result.model,
        status="needs_revision" if result.validation and not result.validation.passed else "draft",
        job=job,
        llm_output=result.llm_output,
        draft=result.draft,
        validation=result.validation,
    )
    save_session(session)
    return session


def _experience_label(experience: Experience) -> str:
    return f"{experience.title} — {experience.organization} ({experience.id})"


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    main()
