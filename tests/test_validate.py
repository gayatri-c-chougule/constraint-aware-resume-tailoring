from pathlib import Path

import pytest
from pydantic import ValidationError

from resume_tailor.models import Constraints, JobDescription, ResumeDraft, TailoringSession
from resume_tailor.storage import (
    load_sample_constraints,
    load_sample_experiences,
    load_sample_preferences,
)
from resume_tailor.validate import ApprovalError, approve_session, preflight_constraints, validate_draft
from tests.helpers import entry_from_experience, valid_sample_draft

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def _codes(result) -> set[str]:
    return {issue.code for issue in result.errors}


def _warning_codes(result) -> set[str]:
    return {issue.code for issue in result.warnings}


def test_sample_constraints_pass_preflight() -> None:
    result = preflight_constraints(load_sample_experiences(), load_sample_constraints())
    assert result.passed
    assert result.errors == []


def test_valid_draft_passes_structural_validation() -> None:
    repository = load_sample_experiences()
    result = validate_draft(
        valid_sample_draft(repository),
        repository,
        load_sample_constraints(),
        load_sample_preferences(),
    )

    assert result.passed
    assert result.errors == []
    assert result.semantic_faithfulness == "not_assessed"
    assert "do not guarantee" in result.semantic_faithfulness_note


def test_omitted_mandatory_experience_fails_even_if_only_missing_from_entries() -> None:
    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections = [section for section in draft.sections if section.name != "education"]

    result = validate_draft(draft, repository, load_sample_constraints())

    assert not result.passed
    assert "missing_required_experience" in _codes(result)
    assert "missing_required_section" in _codes(result)
    assert any("exp_edu_state" in issue.message for issue in result.errors)


def test_selected_ids_do_not_satisfy_mandatory_experience_check() -> None:
    """Mandatory experiences are judged from resume entries, not a selection list."""

    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections = [section for section in draft.sections if section.name != "education"]
    selected_experience_ids = ["exp_work_northstar", "exp_edu_state"]

    result = validate_draft(draft, repository, load_sample_constraints())

    assert "exp_edu_state" in selected_experience_ids
    assert "exp_edu_state" not in draft.experience_ids()
    assert "missing_required_experience" in _codes(result)


def test_invalid_source_references_fail() -> None:
    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections[0].entries[0].bullets[0].source_bullet_ids = ["bul_does_not_exist"]

    result = validate_draft(draft, repository, load_sample_constraints())

    assert not result.passed
    assert "unknown_source_bullet_id" in _codes(result)


def test_source_bullet_must_belong_to_corresponding_experience() -> None:
    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections[0].entries[0].bullets[0].source_bullet_ids = ["bul_edu_coursework"]

    result = validate_draft(draft, repository, load_sample_constraints())

    assert not result.passed
    assert "source_bullet_wrong_experience" in _codes(result)


def test_missing_mandatory_skill_fails_even_when_source_labels_contain_it() -> None:
    repository = load_sample_experiences()
    education = repository.by_id()["exp_edu_state"]
    harbor = repository.by_id()["exp_work_harbor"]
    draft = ResumeDraft.model_validate(
        {
            "summary": {
                "text": "Data engineer focused on warehouse quality.",
                "source_experience_ids": [harbor.id],
                "source_bullet_ids": ["bul_hb_quality"],
            },
            "sections": [
                {
                    "name": "experience",
                    "entries": [
                        {
                            **entry_from_experience(harbor, ["bul_hb_quality"]),
                            "bullets": [
                                {
                                    "text": "Added data-quality checks that cut reporting incidents.",
                                    "source_bullet_ids": ["bul_hb_quality"],
                                }
                            ],
                        }
                    ],
                },
                {
                    "name": "education",
                    "entries": [entry_from_experience(education)],
                },
            ],
        }
    )

    assert "python" in harbor.labels or any("python" in bullet.labels for bullet in harbor.bullets)
    result = validate_draft(draft, repository, load_sample_constraints())

    assert not result.passed
    assert "missing_required_skill" in _codes(result)
    assert any("Source labels alone" in issue.message for issue in result.errors)


def test_contradictory_constraints_fail_preflight() -> None:
    constraints = Constraints.model_validate_json(
        (SAMPLES / "constraints_impossible.json").read_text(encoding="utf-8")
    )
    result = preflight_constraints(load_sample_experiences(), constraints)

    assert not result.passed
    assert "contradictory_experience_constraint" in _codes(result)


def test_unknown_experience_reference_fails_preflight() -> None:
    constraints = load_sample_constraints().model_copy(
        update={"required_experience_ids": ["exp_missing"]}
    )
    result = preflight_constraints(load_sample_experiences(), constraints)

    assert not result.passed
    assert "unknown_required_experience" in _codes(result)


def test_unsupported_required_skill_fails_preflight() -> None:
    constraints = load_sample_constraints().model_copy(update={"required_skills": ["Fortran"]})
    result = preflight_constraints(load_sample_experiences(), constraints)

    assert not result.passed
    assert "unsupported_required_skill" in _codes(result)


def test_identity_field_mismatch_fails() -> None:
    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections[0].entries[0].organization = "Invented Company"

    result = validate_draft(draft, repository, load_sample_constraints())

    assert not result.passed
    assert "identity_field_mismatch" in _codes(result)


def test_blocked_approval_when_validation_fails() -> None:
    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections = [section for section in draft.sections if section.name != "education"]
    session = TailoringSession(
        session_id="ses_blocked",
        mode="mock",
        mock_scenario="missing_required_experience",
        model="mock-v1",
        job=JobDescription(description="Backend engineer with Python API experience."),
        draft=draft,
    )

    with pytest.raises(ApprovalError, match="Approval blocked"):
        approve_session(
            session,
            repository,
            load_sample_constraints(),
            load_sample_preferences(),
        )

    assert session.status == "needs_revision"
    assert session.approved_at is None
    assert session.validation is not None
    assert not session.validation.passed

    session.status = "approved"
    session.approved_at = "2026-12-22T00:00:00+00:00"
    with pytest.raises(ValidationError, match="passing validation"):
        TailoringSession.model_validate(session.model_dump())


def test_passing_draft_can_be_approved() -> None:
    repository = load_sample_experiences()
    session = TailoringSession(
        session_id="ses_ok",
        mode="mock",
        mock_scenario="success",
        model="mock-v1",
        job=JobDescription(description="Backend engineer with Python API experience."),
        draft=valid_sample_draft(repository),
    )

    approved = approve_session(
        session,
        repository,
        load_sample_constraints(),
        load_sample_preferences(),
    )

    assert approved.status == "approved"
    assert approved.approved_at is not None
    assert approved.validation is not None
    assert approved.validation.passed
    assert approved.validation.semantic_faithfulness == "not_assessed"


def test_invented_numbers_emit_non_blocking_warning() -> None:
    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections[0].entries[0].bullets[0].text = (
        "Designed Python payment APIs that served 9 million requests per day."
    )

    result = validate_draft(draft, repository, load_sample_constraints())

    assert result.passed
    assert "potential_unsupported_number" in _warning_codes(result)
    warning = next(
        issue for issue in result.warnings if issue.code == "potential_unsupported_number"
    )
    assert warning.path == "sections[0].entries[0].bullets[0]"
    assert "9" in warning.message


def test_changed_percentages_emit_warning() -> None:
    repository = load_sample_experiences()
    harbor = repository.by_id()["exp_work_harbor"]
    education = repository.by_id()["exp_edu_state"]
    draft = ResumeDraft.model_validate(
        {
            "summary": {
                "text": "Data engineer with Python experience.",
                "source_experience_ids": [harbor.id],
                "source_bullet_ids": ["bul_hb_etl"],
            },
            "sections": [
                {
                    "name": "experience",
                    "entries": [
                        {
                            **entry_from_experience(harbor, ["bul_hb_quality"]),
                            "bullets": [
                                {
                                    "text": "Added data-quality checks that cut reporting incidents by 50 percent.",
                                    "source_bullet_ids": ["bul_hb_quality"],
                                }
                            ],
                        }
                    ],
                },
                {
                    "name": "education",
                    "entries": [entry_from_experience(education)],
                },
            ],
        }
    )

    result = validate_draft(draft, repository, load_sample_constraints())

    assert result.passed
    warning = next(
        issue for issue in result.warnings if issue.code == "potential_unsupported_number"
    )
    assert "50" in warning.message
    assert warning.path == "sections[0].entries[0].bullets[0]"


def test_supported_numbers_do_not_warn() -> None:
    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections[0].entries[0].bullets[0].text = (
        "Designed Python payment APIs that served 2 million requests per day."
    )

    result = validate_draft(draft, repository, load_sample_constraints())

    assert result.passed
    assert "potential_unsupported_number" not in _warning_codes(result)


def test_comma_normalization_treats_grouped_numbers_as_supported() -> None:
    repository = load_sample_experiences().model_copy(deep=True)
    source = repository.bullets_by_id()["bul_ns_apis"][1]
    source.text = "Designed Python payment APIs that served 2,000,000 requests per day."
    draft = valid_sample_draft(repository)
    draft.sections[0].entries[0].bullets[0].text = (
        "Designed Python payment APIs that served 2000000 requests per day."
    )

    result = validate_draft(draft, repository, load_sample_constraints())

    assert result.passed
    assert "potential_unsupported_number" not in _warning_codes(result)


def test_bullets_without_numerical_claims_do_not_warn() -> None:
    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections[0].entries[0].bullets[1].text = (
        "Led a team of engineers delivering ledger reconciliation features."
    )

    result = validate_draft(draft, repository, load_sample_constraints())

    assert result.passed
    assert "potential_unsupported_number" not in _warning_codes(result)


def test_numbers_from_uncited_repository_bullets_do_not_support_claim() -> None:
    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections[0].entries[0].bullets[1].text = (
        "Led a team of four engineers and reduced latency to 180 ms."
    )
    draft.sections[0].entries[0].bullets[1].source_bullet_ids = ["bul_ns_lead"]

    result = validate_draft(draft, repository, load_sample_constraints())

    assert result.passed
    warning = next(
        issue for issue in result.warnings if issue.code == "potential_unsupported_number"
    )
    assert "180" in warning.message
    assert warning.path == "sections[0].entries[0].bullets[1]"


def test_unsupported_number_warning_does_not_block_approval() -> None:
    repository = load_sample_experiences()
    draft = valid_sample_draft(repository)
    draft.sections[0].entries[0].bullets[0].text = (
        "Designed Python payment APIs that served 9 million requests per day."
    )
    session = TailoringSession(
        session_id="ses_number_warning",
        mode="mock",
        mock_scenario="success",
        model="mock-v1",
        job=JobDescription(description="Backend engineer with Python API experience."),
        draft=draft,
    )

    approved = approve_session(
        session,
        repository,
        load_sample_constraints(),
        load_sample_preferences(),
    )

    assert approved.status == "approved"
    assert approved.validation is not None
    assert approved.validation.passed
    assert "potential_unsupported_number" in _warning_codes(approved.validation)
