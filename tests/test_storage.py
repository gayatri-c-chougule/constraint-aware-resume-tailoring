import json
from pathlib import Path

import pytest

from resume_tailor.models import (
    Constraints,
    ExperienceRepository,
    JobDescription,
    Preferences,
    TailoringSession,
    ValidationResult,
)
from resume_tailor.storage import (
    StorageError,
    ensure_runtime_data,
    replace_runtime_with_samples,
    list_session_ids,
    load_constraints,
    load_experiences,
    load_preferences,
    load_sample_constraints,
    load_sample_experiences,
    load_sample_preferences,
    load_session,
    save_constraints,
    save_experiences,
    save_preferences,
    save_session,
    samples_dir,
)


def test_ensure_runtime_data_seeds_from_samples(tmp_path: Path) -> None:
    ensure_runtime_data(data_dir=tmp_path, samples=samples_dir())

    experiences = load_experiences(tmp_path)
    constraints = load_constraints(tmp_path)
    preferences = load_preferences(tmp_path)

    assert experiences == load_sample_experiences()
    assert constraints == load_sample_constraints()
    assert preferences == load_sample_preferences()
    assert (tmp_path / "sessions").is_dir()


def test_replace_runtime_with_samples_overwrites_existing_files(tmp_path: Path) -> None:
    ensure_runtime_data(data_dir=tmp_path, samples=samples_dir())
    save_experiences(ExperienceRepository(experiences=[]), tmp_path)

    replace_runtime_with_samples(data_dir=tmp_path, samples=samples_dir())

    assert load_experiences(tmp_path) == load_sample_experiences()
    assert load_constraints(tmp_path) == load_sample_constraints()
    assert load_preferences(tmp_path) == load_sample_preferences()


def test_ensure_runtime_data_does_not_overwrite_existing_files(tmp_path: Path) -> None:
    ensure_runtime_data(data_dir=tmp_path, samples=samples_dir())
    custom = ExperienceRepository(experiences=[])
    save_experiences(custom, tmp_path)

    ensure_runtime_data(data_dir=tmp_path, samples=samples_dir())

    assert load_experiences(tmp_path).experiences == []


def test_repository_round_trip(tmp_path: Path) -> None:
    repository = load_sample_experiences()
    save_experiences(repository, tmp_path)
    loaded = load_experiences(tmp_path)

    assert loaded == repository
    raw = json.loads((tmp_path / "experiences.json").read_text(encoding="utf-8"))
    assert raw["experiences"][0]["id"] == "exp_work_northstar"


def test_constraints_and_preferences_round_trip(tmp_path: Path) -> None:
    constraints = load_sample_constraints()
    preferences = load_sample_preferences()

    save_constraints(constraints, tmp_path)
    save_preferences(preferences, tmp_path)

    assert load_constraints(tmp_path) == constraints
    assert load_preferences(tmp_path) == preferences


def test_session_round_trip_and_listing(tmp_path: Path) -> None:
    session = TailoringSession(
        session_id="ses_sample_001",
        mode="mock",
        mock_scenario="success",
        model="mock-v1",
        job=JobDescription(
            title="Backend Engineer",
            company="Example Co",
            description="Looking for a Python API engineer.",
        ),
        validation=ValidationResult(),
    )

    path = save_session(session, tmp_path)
    loaded = load_session("ses_sample_001", tmp_path)

    assert path.name == "ses_sample_001.json"
    assert loaded.session_id == session.session_id
    assert loaded.mode == "mock"
    assert loaded.mock_scenario == "success"
    assert loaded.validation is not None
    assert loaded.validation.semantic_faithfulness == "not_assessed"
    assert list_session_ids(tmp_path) == ["ses_sample_001"]


def test_missing_file_raises_storage_error(tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="File not found"):
        load_experiences(tmp_path)


def test_invalid_json_raises_storage_error(tmp_path: Path) -> None:
    (tmp_path / "experiences.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(StorageError, match="Invalid JSON"):
        load_experiences(tmp_path)


def test_schema_failure_raises_storage_error(tmp_path: Path) -> None:
    (tmp_path / "constraints.json").write_text(
        json.dumps({"max_total_bullets": 0}),
        encoding="utf-8",
    )

    with pytest.raises(StorageError, match="Schema validation failed"):
        load_constraints(tmp_path)


def test_saved_models_are_plain_json_objects(tmp_path: Path) -> None:
    save_constraints(Constraints.model_validate(load_sample_constraints().model_dump()), tmp_path)
    save_preferences(Preferences.model_validate(load_sample_preferences().model_dump()), tmp_path)

    constraints_payload = json.loads((tmp_path / "constraints.json").read_text(encoding="utf-8"))
    preferences_payload = json.loads((tmp_path / "preferences.json").read_text(encoding="utf-8"))

    assert isinstance(constraints_payload, dict)
    assert isinstance(preferences_payload["section_order"], list)
