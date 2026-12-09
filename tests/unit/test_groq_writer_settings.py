"""Réglages Groq du writer : longueur de sortie et effort de raisonnement (aucun appel réseau)."""
import sys
import types

import pytest

from slrresearch.core.config import Settings, build_model


@pytest.fixture
def captured(monkeypatch):
    """Remplace langchain_groq par un faux module qui garde les arguments reçus."""
    seen = []
    module = types.ModuleType("langchain_groq")
    module.ChatGroq = lambda **kwargs: seen.append(kwargs) or kwargs
    monkeypatch.setitem(sys.modules, "langchain_groq", module)
    return seen


def _settings(**extra):
    env = {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "fausse-cle", "GROQ_MODEL": "openai/gpt-oss-20b", **extra}
    return Settings.from_env(env)


def test_writer_on_gpt_oss_gets_longer_output_and_low_reasoning(captured):
    build_model(_settings(), "writer")
    assert captured[0]["max_tokens"] == 2500 and captured[0]["reasoning_effort"] == "low"


@pytest.mark.parametrize("role", ["screening", "extraction", "judge", "planner"])
def test_other_roles_are_unchanged(captured, role):
    build_model(_settings(), role)
    assert "max_tokens" not in captured[0] and "reasoning_effort" not in captured[0]


def test_writer_on_another_model_is_unchanged(captured):
    build_model(_settings(GROQ_MODEL_WRITER="qwen/qwen3.8-27b"), "writer")
    assert "max_tokens" not in captured[0] and "reasoning_effort" not in captured[0]
