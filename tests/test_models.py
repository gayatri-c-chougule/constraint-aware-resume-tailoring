from pathlib import Path

import pytest
from pydantic import ValidationError

from resume_tailor.models import (
    Constraints,
    ExperienceRepository,
    JobDescription,
    LlmOutput,
    ResumeDraft,
    TailoringSession,
    ValidationResult,
)
from resume_tailor.storage import (
    load_sample_constraints,
    load_sample_experiences,
    load_sample_preferences,
    samples_dir,
)

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_sample_experiences_have_unique_ids_and_labels() -> None:
    repository = load_sample_experiences()
    ids = [item.id for item in repository.experiences]
    bullet_ids = [bullet.id for item in repository.experiences for bullet in item.bullets]

    assert len(ids) == len(set(ids))
    assert len(bullet_ids) == len(set(bullet_ids))
    assert all(item.labels for item in repository.experiences)
    assert "exp_edu_state" in repository.by_id()
    assert "bul_ns_apis" in repository.bullets_by_id()


def test_sample_constraints_and_preferences_load() -> None:
    constraints = load_sample_constraints()
    preferences = load_sample_preferences()

    assert constraints.required_experience_ids == ["exp_edu_state"]
    assert constraints.required_skills == ["Python"]
    assert constraints.lock_identity_fields is True
    assert constraints.require_source_ids is True
    assert preferences.include_summary is True
    assert "education" in preferences.section_order


def test_impossible_constraint_sample_is_schema_valid() -> None:
    payload = (SAMPLES / "constraints_impossible.json").read_text(encoding="utf-8")
    constraints = Constraints.model_validate_json(payload)

    required = set(constraints.required_experience_ids)
    forbidden = set(constraints.forbidden_experience_ids)
    assert required & forbidden == {"exp_edu_state"}


def test_duplicate_experience_ids_are_rejected() -> None:
    repository = load_sample_experiences()
    payload = repository.model_dump()
    payload["experiences"].append(payload["experiences"][0])

    with pytest.raises(ValidationError, match="Duplicate experience IDs"):
        ExperienceRepository.model_validate(payload)


def test_llm_output_does_not_accept_identity_fields() -> None:
    output = LlmOutput.model_validate(
        {
            "selected_experience_ids": ["exp_work_northstar"],
            "selection_rationale": "Python APIs match the role.",
            "summary": {
                "text": "Backend engineer focused on Python APIs.",
                "source_experience_ids": ["exp_work_northstar"],
                "source_bullet_ids": ["bul_ns_apis"],
            },
            "sections": [
                {
                    "name": "experience",
                    "entries": [
                        {
                            "experience_id": "exp_work_northstar",
                            "title": "Invented Title",
                            "organization": "Invented Co",
                            "bullets": [
                                {
                                    "text": "Designed Python payment APIs.",
                                    "source_bullet_ids": ["bul_ns_apis"],
                                }
                            ],
                        }
                    ],
                }
            ],
        }
    )

    entry = output.sections[0].entries[0]
    assert entry.experience_id == "exp_work_northstar"
    assert not hasattr(entry, "title")
    assert "title" not in entry.model_dump()
    assert "organization" not in entry.model_dump()


def test_resume_draft_collects_entry_ids_and_content() -> None:
    draft = ResumeDraft.model_validate(
        {
            "summary": {
                "text": "Engineer with Python API experience.",
                "source_experience_ids": ["exp_work_northstar"],
                "source_bullet_ids": ["bul_ns_apis"],
            },
            "sections": [
                {
                    "name": "experience",
                    "entries": [
                        {
                            "experience_id": "exp_work_northstar",
                            "title": "Senior Software Engineer",
                            "organization": "Northstar Payments",
                            "location": "Remote",
                            "start": "2021-04",
                            "end": None,
                            "bullets": [
                                {
                                    "text": "Designed Python payment APIs that served 2 million requests per day.",
                                    "source_bullet_ids": ["bul_ns_apis"],
                                }
                            ],
                        }
                    ],
                },
                {
                    "name": "skills",
                    "skill_lines": [
                        {
                            "text": "Python, SQL, API design",
                            "source_experience_ids": ["exp_skill_core"],
                            "source_bullet_ids": ["bul_skill_python", "bul_skill_sql"],
                        }
                    ],
                },
            ],
        }
    )

    assert draft.experience_ids() == ["exp_work_northstar"]
    assert any("Python" in text for text in draft.content_texts())


def test_approved_session_requires_passing_validation() -> None:
    job = JobDescription(description="Backend engineer with Python API experience.")
    validation = ValidationResult(
        errors=[{"code": "missing_required_experience", "message": "Education is missing."}]
    )

    with pytest.raises(ValidationError, match="passing validation"):
        TailoringSession(
            session_id="ses_invalid_approval",
            mode="mock",
            mock_scenario="missing_required_experience",
            model="mock-v1",
            status="approved",
            job=job,
            validation=validation,
            approved_at="2026-12-22T00:00:00+00:00",
        )


def test_validation_result_does_not_claim_semantic_faithfulness() -> None:
    result = ValidationResult()
    assert result.semantic_faithfulness == "not_assessed"
    assert "do not guarantee" in result.semantic_faithfulness_note
    assert result.passed is True


def test_samples_dir_points_at_committed_fixtures() -> None:
    assert samples_dir() == SAMPLES
    assert (SAMPLES / "experiences.json").exists()
