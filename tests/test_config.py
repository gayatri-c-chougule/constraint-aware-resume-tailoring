from resume_tailor.config import load_settings


def test_default_settings_use_mock_mode(monkeypatch) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MOCK_SCENARIO", raising=False)

    settings = load_settings(env_file=None)

    assert settings.llm_mode == "mock"
    assert settings.mock_scenario == "success"
    assert settings.openai_api_key is None
