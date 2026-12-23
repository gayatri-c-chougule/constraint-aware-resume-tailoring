"""JSON persistence for repository data, settings, and tailoring sessions."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from resume_tailor.models import (
    Constraints,
    ExperienceRepository,
    Preferences,
    TailoringSession,
    utc_now_iso,
)

T = TypeVar("T", bound=BaseModel)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
SESSIONS_DIR = DATA_DIR / "sessions"

EXPERIENCES_FILE = "experiences.json"
CONSTRAINTS_FILE = "constraints.json"
PREFERENCES_FILE = "preferences.json"

RUNTIME_FILES = (EXPERIENCES_FILE, CONSTRAINTS_FILE, PREFERENCES_FILE)


class StorageError(Exception):
    """Raised when JSON storage cannot be read or written."""


def experiences_path(data_dir: Path | None = None) -> Path:
    return (data_dir or DATA_DIR) / EXPERIENCES_FILE


def constraints_path(data_dir: Path | None = None) -> Path:
    return (data_dir or DATA_DIR) / CONSTRAINTS_FILE


def preferences_path(data_dir: Path | None = None) -> Path:
    return (data_dir or DATA_DIR) / PREFERENCES_FILE


def sessions_dir(data_dir: Path | None = None) -> Path:
    return (data_dir or DATA_DIR) / "sessions"


def samples_dir() -> Path:
    return SAMPLES_DIR


def ensure_runtime_data(data_dir: Path | None = None, samples: Path | None = None) -> None:
    """Copy synthetic samples into runtime files when those files are missing."""

    target = data_dir or DATA_DIR
    source = samples or SAMPLES_DIR
    target.mkdir(parents=True, exist_ok=True)
    sessions_dir(target).mkdir(parents=True, exist_ok=True)

    for filename in RUNTIME_FILES:
        destination = target / filename
        sample = source / filename
        if destination.exists():
            continue
        if not sample.exists():
            raise StorageError(f"Missing sample file: {sample}")
        shutil.copyfile(sample, destination)


def replace_runtime_with_samples(
    data_dir: Path | None = None, samples: Path | None = None
) -> None:
    """Overwrite runtime repository and settings with the synthetic sample files."""

    target = data_dir or DATA_DIR
    source = samples or SAMPLES_DIR
    target.mkdir(parents=True, exist_ok=True)
    sessions_dir(target).mkdir(parents=True, exist_ok=True)

    for filename in RUNTIME_FILES:
        sample = source / filename
        if not sample.exists():
            raise StorageError(f"Missing sample file: {sample}")
        shutil.copyfile(sample, target / filename)


def load_experiences(data_dir: Path | None = None) -> ExperienceRepository:
    return _load_model(experiences_path(data_dir), ExperienceRepository)


def save_experiences(
    repository: ExperienceRepository, data_dir: Path | None = None
) -> None:
    _save_model(experiences_path(data_dir), repository)


def load_constraints(data_dir: Path | None = None) -> Constraints:
    return _load_model(constraints_path(data_dir), Constraints)


def save_constraints(constraints: Constraints, data_dir: Path | None = None) -> None:
    _save_model(constraints_path(data_dir), constraints)


def load_preferences(data_dir: Path | None = None) -> Preferences:
    return _load_model(preferences_path(data_dir), Preferences)


def save_preferences(preferences: Preferences, data_dir: Path | None = None) -> None:
    _save_model(preferences_path(data_dir), preferences)


def load_sample_experiences() -> ExperienceRepository:
    return _load_model(SAMPLES_DIR / EXPERIENCES_FILE, ExperienceRepository)


def load_sample_constraints() -> Constraints:
    return _load_model(SAMPLES_DIR / CONSTRAINTS_FILE, Constraints)


def load_sample_preferences() -> Preferences:
    return _load_model(SAMPLES_DIR / PREFERENCES_FILE, Preferences)


def save_session(session: TailoringSession, data_dir: Path | None = None) -> Path:
    session.updated_at = utc_now_iso()
    path = sessions_dir(data_dir) / f"{session.session_id}.json"
    _save_model(path, session)
    return path


def load_session(session_id: str, data_dir: Path | None = None) -> TailoringSession:
    path = sessions_dir(data_dir) / f"{session_id}.json"
    return _load_model(path, TailoringSession)


def list_session_ids(data_dir: Path | None = None) -> list[str]:
    directory = sessions_dir(data_dir)
    if not directory.exists():
        return []
    return sorted(path.stem for path in directory.glob("*.json"))


def _load_model(path: Path, model_type: type[T]) -> T:
    if not path.exists():
        raise StorageError(f"File not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StorageError(f"Invalid JSON in {path}: {exc}") from exc
    try:
        return model_type.model_validate(payload)
    except Exception as exc:
        raise StorageError(f"Schema validation failed for {path}: {exc}") from exc


def _save_model(path: Path, model: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(model.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(path)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise StorageError(f"Could not write {path}: {exc}") from exc
