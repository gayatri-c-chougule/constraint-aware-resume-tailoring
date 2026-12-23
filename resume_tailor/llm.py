"""Mock and live LLM clients sharing one completion interface."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable, Protocol

from resume_tailor.config import Settings
from resume_tailor.models import (
    Constraints,
    Experience,
    ExperienceRepository,
    JobDescription,
    LlmOutput,
    MockScenario,
    Preferences,
)

SIMULATED_GENERATION_NOTICE = (
    "SIMULATED GENERATION (mock mode): this draft was produced locally "
    "without an LLM API call."
)

HttpPost = Callable[[str, dict[str, str], dict, int], tuple[int, str]]


class LlmError(Exception):
    """Base error for LLM client failures."""


class MissingCredentialsError(LlmError):
    """Raised when live mode is requested without an API key."""


class LlmApiError(LlmError):
    """Raised when the live provider request fails."""


class LlmClient(Protocol):
    mode: str
    model_name: str
    simulated: bool

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return the model text for a chat-style message list."""


class MockLlmClient:
    """Deterministic local generator. Clearly simulated; needs no credentials."""

    mode = "mock"
    simulated = True

    def __init__(
        self,
        repository: ExperienceRepository,
        constraints: Constraints,
        preferences: Preferences,
        job: JobDescription,
        scenario: MockScenario = "success",
    ) -> None:
        self.repository = repository
        self.constraints = constraints
        self.preferences = preferences
        self.job = job
        self.scenario = scenario
        self.model_name = f"mock-v1:{scenario}"
        self.notice = SIMULATED_GENERATION_NOTICE

    def complete(self, messages: list[dict[str, str]]) -> str:
        del messages  # Mock output is derived from repository data, not the prompt.
        payload = build_mock_output(
            repository=self.repository,
            constraints=self.constraints,
            preferences=self.preferences,
            job=self.job,
            scenario=self.scenario,
        )
        return payload.model_dump_json()


class LiveLlmClient:
    """Minimal OpenAI-compatible chat completions client."""

    mode = "live"
    simulated = False

    def __init__(
        self,
        api_key: str | None,
        model_name: str,
        base_url: str,
        timeout_seconds: int = 60,
        json_mode: bool = True,
        http_post: HttpPost | None = None,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.json_mode = json_mode
        self.http_post = http_post or _urllib_post
        self.notice = None

    @classmethod
    def from_settings(
        cls, settings: Settings, http_post: HttpPost | None = None
    ) -> LiveLlmClient:
        return cls(
            api_key=settings.openai_api_key,
            model_name=settings.openai_model,
            base_url=settings.openai_base_url,
            timeout_seconds=settings.openai_timeout_seconds,
            json_mode=settings.openai_json_mode,
            http_post=http_post,
        )

    def complete(self, messages: list[dict[str, str]]) -> str:
        if not self.api_key:
            raise MissingCredentialsError(
                "Live LLM mode requires OPENAI_API_KEY. "
                "Set the variable or switch LLM_MODE to mock."
            )

        body: dict = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0,
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        try:
            status, raw = self.http_post(url, headers, body, self.timeout_seconds)
        except LlmApiError:
            raise
        except Exception as exc:
            raise LlmApiError(f"Live LLM request failed: {exc}") from exc

        if status >= 400:
            raise LlmApiError(f"Live LLM API returned HTTP {status}: {raw[:500]}")

        try:
            payload = json.loads(raw)
            content = payload["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LlmApiError(
                "Live LLM API response was missing choices[0].message.content"
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise LlmApiError("Live LLM API returned an empty completion")
        return content


def build_client(
    settings: Settings,
    repository: ExperienceRepository,
    constraints: Constraints,
    preferences: Preferences,
    job: JobDescription,
    http_post: HttpPost | None = None,
) -> MockLlmClient | LiveLlmClient:
    if settings.llm_mode == "mock":
        return MockLlmClient(
            repository=repository,
            constraints=constraints,
            preferences=preferences,
            job=job,
            scenario=settings.mock_scenario,
        )
    return LiveLlmClient.from_settings(settings, http_post=http_post)


def build_mock_output(
    repository: ExperienceRepository,
    constraints: Constraints,
    preferences: Preferences,
    job: JobDescription,
    scenario: MockScenario,
) -> LlmOutput:
    """Build a reproducible LlmOutput from repository records."""

    forbidden = set(constraints.forbidden_experience_ids)
    required = [
        experience_id
        for experience_id in constraints.required_experience_ids
        if experience_id not in forbidden
    ]
    omit_required = scenario == "missing_required_experience"

    eligible = [
        experience
        for experience in repository.experiences
        if experience.id not in forbidden
        and not (omit_required and experience.id in required)
    ]
    ranked = sorted(
        eligible,
        key=lambda item: (-_relevance_score(item, job), item.id),
    )

    selected: list[Experience] = []
    selected_ids: set[str] = set()

    def add(experience: Experience) -> None:
        if experience.id not in selected_ids:
            selected.append(experience)
            selected_ids.add(experience.id)

    if not omit_required:
        by_id = repository.by_id()
        for experience_id in required:
            if experience_id in by_id and experience_id not in forbidden:
                add(by_id[experience_id])

    for section_name in constraints.required_sections:
        match = _first_of_section_type(ranked, section_name)
        if match is not None:
            add(match)

    if preferences.include_summary or "skills" in preferences.section_order:
        skill_match = next((item for item in ranked if item.type == "skill"), None)
        if skill_match is not None:
            add(skill_match)

    for experience in ranked:
        if experience.type not in {"work", "project"}:
            continue
        if experience.id in selected_ids:
            continue
        if _reserved_bullets(selected) >= constraints.max_total_bullets:
            break
        add(experience)

    sections = _sections_from_selection(selected, constraints, preferences)
    selected_experience_ids = [experience.id for experience in selected]
    summary = None
    if preferences.include_summary and selected:
        source = selected[0]
        source_bullet_ids = [source.bullets[0].id] if source.bullets else []
        summary_text = _clip(
            f"{source.title} with experience in {', '.join(source.labels[:3]) or source.organization}.",
            constraints.max_summary_chars,
        )
        summary = {
            "text": summary_text,
            "source_experience_ids": [source.id],
            "source_bullet_ids": source_bullet_ids,
        }

    rationale = (
        "Simulated selection ranked repository experiences by token overlap "
        "with the job description and applied mandatory constraints."
    )
    if omit_required:
        rationale = (
            "Simulated invalid scenario: mandatory experiences were omitted "
            "so the validator can be exercised."
        )

    return LlmOutput.model_validate(
        {
            "selected_experience_ids": selected_experience_ids,
            "selection_rationale": rationale,
            "summary": summary,
            "sections": sections,
        }
    )


def _sections_from_selection(
    selected: list[Experience],
    constraints: Constraints,
    preferences: Preferences,
) -> list[dict]:
    remaining = constraints.max_total_bullets
    sections: list[dict] = []
    type_to_section = {
        "work": "experience",
        "project": "projects",
        "education": "education",
        "certification": "certifications",
        "skill": "skills",
    }

    ordered_names: list[str] = []
    for name in preferences.section_order:
        if name != "summary" and name not in ordered_names:
            ordered_names.append(name)
    for name in ("experience", "projects", "skills", "education", "certifications"):
        if name not in ordered_names:
            ordered_names.append(name)

    grouped: dict[str, list[Experience]] = {name: [] for name in ordered_names}
    for experience in selected:
        grouped[type_to_section[experience.type]].append(experience)

    for name in ordered_names:
        experiences = grouped.get(name, [])
        if not experiences:
            continue
        if name == "skills":
            skill_lines = []
            source_ids = []
            bullet_ids = []
            texts = []
            for experience in experiences:
                source_ids.append(experience.id)
                for bullet in experience.bullets:
                    texts.append(bullet.text)
                    bullet_ids.append(bullet.id)
            if texts:
                skill_lines.append(
                    {
                        "text": ", ".join(texts),
                        "source_experience_ids": source_ids,
                        "source_bullet_ids": bullet_ids,
                    }
                )
            sections.append({"name": "skills", "entries": [], "skill_lines": skill_lines})
            continue

        entries = []
        for experience in experiences:
            if remaining <= 0:
                break
            bullets = []
            for bullet in experience.bullets:
                if remaining <= 0:
                    break
                bullets.append(
                    {
                        "text": _clip(bullet.text, constraints.max_bullet_chars),
                        "source_bullet_ids": [bullet.id],
                    }
                )
                remaining -= 1
            if experience.bullets and not bullets:
                break
            entries.append({"experience_id": experience.id, "bullets": bullets})
        sections.append({"name": name, "entries": entries, "skill_lines": []})
    return sections


def _first_of_section_type(experiences: list[Experience], section_name: str) -> Experience | None:
    expected = {
        "experience": "work",
        "projects": "project",
        "skills": "skill",
        "education": "education",
        "certifications": "certification",
    }.get(section_name)
    if expected is None:
        return None
    return next((item for item in experiences if item.type == expected), None)


def _relevance_score(experience: Experience, job: JobDescription) -> int:
    job_tokens = _tokens(f"{job.title} {job.company} {job.description}")
    experience_tokens = _tokens(
        " ".join(
            [
                experience.title,
                experience.organization,
                *experience.labels,
                *(bullet.text for bullet in experience.bullets),
            ]
        )
    )
    return len(job_tokens & experience_tokens)


def _tokens(text: str) -> set[str]:
    token = []
    current = []
    for char in text.lower():
        if char.isalnum():
            current.append(char)
        elif current:
            token.append("".join(current))
            current = []
    if current:
        token.append("".join(current))
    return {item for item in token if len(item) > 2}


def _reserved_bullets(experiences: list[Experience]) -> int:
    return sum(1 for experience in experiences if experience.type != "skill" and experience.bullets)


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit]


def _urllib_post(
    url: str, headers: dict[str, str], body: dict, timeout_seconds: int
) -> tuple[int, str]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return response.getcode(), response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, raw
    except urllib.error.URLError as exc:
        raise LlmApiError(f"Live LLM request failed: {exc.reason}") from exc
