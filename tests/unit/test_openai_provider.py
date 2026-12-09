"""Fournisseur LLM « openai » (toute API compatible OpenAI : Mistral, Cerebras, OpenRouter...). Aucun reseau."""
import sys

import pytest

from slrresearch.core.config import Settings, build_model
from slrresearch.core.errors import ConfigError

ENV = {"LLM_PROVIDER": "openai", "OPENAI_BASE_URL": "https://api.exemple.test/v1", "OPENAI_API_KEY": "fausse-cle",
       "OPENAI_MODEL": "modele-principal"}


def test_settings_read_openai_variables_and_role_models():
    s = Settings.from_env({**ENV, "OPENAI_MODEL_JUDGE": "modele-juge"})
    assert (s.llm_provider, s.openai_base_url, s.openai_api_key) == ("openai", "https://api.exemple.test/v1", "fausse-cle")
    assert s.model_for("extraction") == "modele-principal" and s.model_for("judge") == "modele-juge"
    assert s.judge_is_independent


def test_judge_is_not_independent_without_a_judge_model():
    assert not Settings.from_env(ENV).judge_is_independent


def test_other_providers_are_unchanged():
    assert Settings.from_env({}).llm_provider == "ollama"
    assert Settings.from_env({"LLM_PROVIDER": "groq", "GROQ_MODEL": "g"}).model_for("writer") == "g"


@pytest.mark.parametrize("missing", ["OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"])
def test_missing_variable_gives_a_clear_error(missing):
    env = {k: v for k, v in ENV.items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        build_model(Settings.from_env(env), "extraction")


def test_build_openai_model_uses_base_url_key_and_model():
    pytest.importorskip("langchain_openai")
    model = build_model(Settings.from_env({**ENV, "OPENAI_MODEL_WRITER": "modele-redacteur", "LLM_TIMEOUT": "33"}), "writer")
    assert model.model_name == "modele-redacteur"
    assert model.openai_api_base == "https://api.exemple.test/v1"
    assert model.temperature == 0 and model.request_timeout == 33


def test_missing_package_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_openai", None)  # simule « paquet non installe »
    with pytest.raises(ConfigError, match="pip install langchain-openai"):
        build_model(Settings.from_env(ENV), "extraction")