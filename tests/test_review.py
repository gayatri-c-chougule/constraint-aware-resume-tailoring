from resume_tailor.models import JobDescription, TailoringSession
from resume_tailor.render import render_markdown
from resume_tailor.review import (
    apply_draft_update,
    describe_source_references,
    experience_inclusion_report,
    missing_required_experience_ids,
    restore_experience,
    update_bullet_text,
)
from resume_tailor.storage import (
    load_sample_constraints,
    load_sample_experiences,
    load_sample_preferences,
)
from resume_tailor.validate import ApprovalError, approve_session, validate_draft
from tests.helpers import valid_sample_draft


def _session(draft) -> TailoringSession:
    return TailoringSession(
        session_id="ses_review",
        mode="mock",
        mock_scenario="missing_required_experience",
        model="mock-v1",
        job=JobDescription(description="Backend engineer with Python API experience."),
        draft=draft,
    )


def test_source_comparison_reports_ok_missing_and_invalid_references() -> None:
    repository = load_sample_experiences()

    ok = describe_source_references(["bul_ns_apis"], repository, "exp_work_northstar")
    missing = describe_source_references([], repository, "exp_work_northstar")
    invalid = describe_source_references(["bul_missing"], repository, "exp_work_northstar")
    wrong = describe_source_references(["bul_edu_coursework"], repository, "exp_work_northstar")

    assert ok[0].status == "ok"
    assert ok[0].source_text.startswith("Designed Python payment APIs")
    assert missing[0].status == "missing"
    assert invalid[0].status == "invalid"
    assert wrong[0].status == "wrong_experience"


def test_bullet_edit_preserves_source_ids_and_revalidates() -> None:
    repository = load_sample_experiences()
    constraints = load_sample_constraints()
    preferences = load_sample_preferences()
    draft = valid_sample_draft(repository)
    original_ids = list(draft.sections[0].entries[0].bullets[0].source_bullet_ids)

    edited = update_bullet_text(
        draft, 0, 0, 0, "Designed Python payment APIs for high-volume traffic."
    )
    session = apply_draft_update(
        _session(draft), edited, repository, constraints, preferences
    )

    assert edited.sections[0].entries[0].bullets[0].source_bullet_ids == original_ids
    assert session.validation is not None
    assert session.validation.passed
    assert session.status == "draft"


def test_restore_omitted_mandatory_experience_recovers_validation() -> None:
    repository = load_sample_experiences()
    constraints = load_sample_constraints()
    preferences = load_sample_preferences()
    draft = valid_sample_draft(repository)
    draft.sections = [section for section in draft.sections if section.name != "education"]

    assert missing_required_experience_ids(draft, constraints) == ["exp_edu_state"]
    failed = validate_draft(draft, repository, constraints, preferences)
    assert not failed.passed

    restored = restore_experience(draft, repository.by_id()["exp_edu_state"])
    session = apply_draft_update(
        _session(draft), restored, repository, constraints, preferences
    )

    education = next(section for section in restored.sections if section.name == "education")
    assert education.entries[0].experience_id == "exp_edu_state"
    assert education.entries[0].bullets[0].source_bullet_ids == ["bul_edu_coursework"]
    assert session.validation is not None
    assert session.validation.passed


def test_approval_blocked_until_restored_draft_passes() -> None:
    repository = load_sample_experiences()
    constraints = load_sample_constraints()
    preferences = load_sample_preferences()
    draft = valid_sample_draft(repository)
    draft.sections = [section for section in draft.sections if section.name != "education"]
    session = _session(draft)

    try:
        approve_session(session, repository, constraints, preferences)
        raise AssertionError("Approval should have been blocked")
    except ApprovalError:
        pass

    restored = restore_experience(draft, repository.by_id()["exp_edu_state"])
    session = apply_draft_update(session, restored, repository, constraints, preferences)
    approved = approve_session(session, repository, constraints, preferences)

    assert approved.status == "approved"
    assert approved.approved_at is not None


def test_later_correction_invalidates_approval() -> None:
    repository = load_sample_experiences()
    constraints = load_sample_constraints()
    preferences = load_sample_preferences()
    session = approve_session(
        _session(valid_sample_draft(repository)),
        repository,
        constraints,
        preferences,
    )
    edited = update_bullet_text(
        session.draft, 0, 0, 0, "Designed Python payment APIs after review."
    )
    updated = apply_draft_update(session, edited, repository, constraints, preferences)

    assert updated.status != "approved"
    assert updated.approved_at is None


def test_inclusion_report_lists_included_and_excluded_experiences() -> None:
    repository = load_sample_experiences()
    constraints = load_sample_constraints()
    draft = valid_sample_draft(repository)
    validation = validate_draft(draft, repository, constraints)

    report = experience_inclusion_report(draft, repository, constraints, validation)
    included_ids = {item.experience_id for item in report.included}
    excluded_ids = {item.experience_id for item in report.excluded}

    assert included_ids == {"exp_work_northstar", "exp_edu_state"}
    assert excluded_ids == {
        "exp_work_harbor",
        "exp_proj_cli",
        "exp_skill_core",
    }
    northstar = next(item for item in report.included if item.experience_id == "exp_work_northstar")
    education = next(item for item in report.included if item.experience_id == "exp_edu_state")
    harbor = next(item for item in report.excluded if item.experience_id == "exp_work_harbor")
    assert northstar.title == "Senior Software Engineer"
    assert northstar.organization == "Northstar Payments"
    assert northstar.category == "optional"
    assert education.category == "mandatory"
    assert harbor.title == "Data Engineer"
    assert harbor.organization == "Harbor Analytics"
    assert harbor.category == "optional"
    assert report.missing_mandatory_errors == []


def test_inclusion_report_reuses_missing_mandatory_validation_errors() -> None:
    repository = load_sample_experiences()
    constraints = load_sample_constraints().model_copy(
        update={"forbidden_experience_ids": ["exp_work_harbor"]}
    )
    draft = valid_sample_draft(repository)
    draft.sections = [section for section in draft.sections if section.name != "education"]
    validation = validate_draft(draft, repository, constraints)

    report = experience_inclusion_report(draft, repository, constraints, validation)
    excluded = {item.experience_id: item for item in report.excluded}

    assert "exp_edu_state" in excluded
    assert excluded["exp_edu_state"].category == "mandatory"
    assert excluded["exp_work_harbor"].category == "forbidden"
    assert [issue.code for issue in report.missing_mandatory_errors] == [
        "missing_required_experience"
    ]
    assert any("exp_edu_state" in issue.message for issue in report.missing_mandatory_errors)


def test_inclusion_report_updates_after_restore() -> None:
    repository = load_sample_experiences()
    constraints = load_sample_constraints()
    preferences = load_sample_preferences()
    draft = valid_sample_draft(repository)
    draft.sections = [section for section in draft.sections if section.name != "education"]
    before = experience_inclusion_report(
        draft,
        repository,
        constraints,
        validate_draft(draft, repository, constraints, preferences),
    )

    restored = restore_experience(draft, repository.by_id()["exp_edu_state"])
    session = apply_draft_update(
        _session(draft), restored, repository, constraints, preferences
    )
    after = experience_inclusion_report(
        session.draft, repository, constraints, session.validation
    )

    assert "exp_edu_state" in {item.experience_id for item in before.excluded}
    assert before.missing_mandatory_errors
    assert "exp_edu_state" in {item.experience_id for item in after.included}
    assert after.missing_mandatory_errors == []


def test_markdown_export_omits_internal_ids_and_validation_metadata() -> None:
    repository = load_sample_experiences()
    markdown = render_markdown(valid_sample_draft(repository))

    assert "Northstar Payments" in markdown
    assert "Designed Python payment APIs" in markdown
    assert "exp_work_northstar" not in markdown
    assert "bul_ns_apis" not in markdown
    assert "semantic_faithfulness" not in markdown
    assert "missing_required_experience" not in markdown
