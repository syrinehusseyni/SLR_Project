"""Un fournisseur propre a un role (ex. WRITER_PROVIDER=openai) : le reste garde LLM_PROVIDER. Aucun reseau."""
import pytest

from slrresearch.core.config import Settings, build_model
from slrresearch.core.errors import ConfigError

BASE = {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "fausse-cle", "GROQ_MODEL": "groq-principal",
        "GROQ_MODEL_JUDGE": "groq-juge"}
OPENAI = {"OPENAI_BASE_URL": "https://api.exemple.test/v1", "OPENAI_API_KEY": "autre-cle", "OPENAI_MODEL": "modele-ouvert"}


def test_without_role_provider_nothing_changes():
    s = Settings.from_env(BASE)
    assert s.role_providers == {} and all(s.provider_for(r) == "groq" for r in ("writer", "judge", "extraction"))
    assert s.model_for("writer") == "groq-principal" and s.model_for("judge") == "groq-juge"


def test_writer_can_use_another_provider_while_others_stay():
    s = Settings.from_env({**BASE, **OPENAI, "WRITER_PROVIDER": "openai"})
    assert s.provider_for("writer") == "openai" and s.model_for("writer") == "modele-ouvert"
    assert s.provider_for("planner") == "groq" and s.model_for("planner") == "groq-principal"
    assert s.model_for("judge") == "groq-juge"


def test_model_override_is_read_for_the_provider_of_the_role():
    s = Settings.from_env({**BASE, **OPENAI, "WRITER_PROVIDER": "openai", "OPENAI_MODEL_WRITER": "redacteur",
                           "GROQ_MODEL_WRITER": "ignore"})
    assert s.model_for("writer") == "redacteur"  # OPENAI_MODEL_WRITER, pas GROQ_MODEL_WRITER


def test_several_roles_can_move_together():
    s = Settings.from_env({**BASE, **OPENAI, "WRITER_PROVIDER": "openai", "PLANNER_PROVIDER": "openai"})
    assert {r: s.provider_for(r) for r in ("planner", "writer", "extraction")} == {
        "planner": "openai", "writer": "openai", "extraction": "groq"}


def test_unknown_role_provider_is_refused():
    with pytest.raises(ConfigError, match="WRITER_PROVIDER"):
        Settings.from_env({**BASE, "WRITER_PROVIDER": "nimportequoi"})


def test_provider_for_unknown_role_is_refused():
    with pytest.raises(ConfigError, match="role inconnu"):
        Settings.from_env(BASE).provider_for("cuisinier")


def test_each_role_builds_the_model_of_its_provider():
    pytest.importorskip("langchain_openai")
    pytest.importorskip("langchain_groq")
    s = Settings.from_env({**BASE, **OPENAI, "WRITER_PROVIDER": "openai"})
    writer = build_model(s, "writer")
    judge = build_model(s, "judge")
    assert type(writer).__name__ == "ChatOpenAI" and writer.openai_api_base == "https://api.exemple.test/v1"
    assert type(judge).__name__ == "ChatGroq" and judge.model_name == "groq-juge"


def test_other_roles_do_not_need_the_openai_variables():
    pytest.importorskip("langchain_groq")
    s = Settings.from_env({**BASE, "WRITER_PROVIDER": "openai"})  # aucune variable OPENAI_*
    assert build_model(s, "judge").model_name == "groq-juge"  # le juge marche
    with pytest.raises(ConfigError, match="OPENAI_BASE_URL"):  # seul le writer reclame la config openai
        build_model(s, "writer")


def test_judge_independence_follows_the_models_of_each_role():
    s = Settings.from_env({**BASE, **OPENAI, "JUDGE_PROVIDER": "openai"})
    assert s.model_for("judge") == "modele-ouvert" and s.judge_is_independent