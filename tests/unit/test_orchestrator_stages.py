"""Fabrique des vraies etapes et options : verifie les noms d'options contre les vrais constructeurs."""
import pytest

import cli
from slrresearch.core.config import Settings
from slrresearch.core.errors import ConfigError
from slrresearch.orchestrator.pipeline import PIPELINE
from slrresearch.orchestrator.runner import BUDGET_KEYS
from slrresearch.orchestrator.stages import DEFAULT_OPTIONS, build_builders, load_options

INDEPENDENT = Settings(role_models={"judge": "autre-modele"})


def stage_options(step_key):
    return {k: v for k, v in DEFAULT_OPTIONS[step_key].items() if k not in BUDGET_KEYS}


def test_every_step_has_default_options_and_a_builder():
    assert set(DEFAULT_OPTIONS) == {s.key for s in PIPELINE} == set(build_builders(env={}))


def test_default_options_build_every_real_stage():
    """Un nom d'option faux (faute de frappe) ferait echouer ici, sans aucun lancement."""
    builders = build_builders(env={}, progress=None)
    for step in PIPELINE:
        options = stage_options(step.key)
        if step.key == "questions":
            options["topic"] = "sujet"
        stage = builders[step.key](options, INDEPENDENT)
        assert hasattr(stage, "run"), step.key


def test_unknown_option_is_a_clear_config_error():
    builders = build_builders(env={}, progress=None)
    with pytest.raises(ConfigError, match="option invalide"):
        builders["quality"]({"pause_secondes": 3}, INDEPENDENT)


def test_questions_needs_a_topic():
    with pytest.raises(ConfigError, match="--topic"):
        build_builders(env={})["questions"]({}, Settings())


def test_judge_must_differ_from_extractor_for_fidelity_and_quality():
    builders = build_builders(env={}, progress=None)
    for key in ("fidelity", "quality"):
        with pytest.raises(ConfigError, match="doit différer"):
            builders[key](stage_options(key), Settings())


def test_defaults_match_the_cli_defaults():
    """Les memes reglages que la commande CLI de l'etape : sinon les empreintes de cache changent."""
    parser = cli._parser()
    mapping = {
        "screening": {"max_calls": "max_calls", "min_confidence": "min_confidence", "pause": "pause",
                      "retries": "retries", "retry_wait": "retry_wait"},
        "download": {"max_calls": "max_calls", "max_http_calls": "max_calls", "max_mb": "max_mb", "pause": "pause",
                     "min_title_coverage": "min_title_coverage", "on_missing": "on_missing"},
        "extraction": {"chunk_size": "chunk_size", "chunk_overlap": "chunk_overlap"},
        "studycards": {"max_calls": "max_calls", "top_k": "top_k", "retrieval_mode": "retrieval_mode", "pause": "pause"},
        "fidelity": {"max_calls": "max_calls", "pause": "pause"},
        "facet-evidence": {"max_calls": "max_calls", "top_k": "top_k", "retrieval_mode": "retrieval_mode", "pause": "pause"},
        "quality": {"max_calls": "max_calls", "pause": "pause", "review_confidence": "review_confidence"},
        "synthesis": {"max_calls": "max_calls", "pause": "pause"},
        "search": {"results_per_query": "limit"},
        "questions": {"n_questions": "n"},
    }
    for step_key, options in mapping.items():
        extra = ["--topic", "t"] if step_key == "questions" else []
        args = parser.parse_args([step_key, "--run-id", "x"] + extra)
        for option, dest in options.items():
            assert DEFAULT_OPTIONS[step_key][option] == getattr(args, dest), f"{step_key}.{option}"


# -- fichier d'options ---------------------------------------------------------------
def test_missing_options_file_gives_defaults(tmp_path):
    assert load_options(tmp_path / "absent.yaml") == DEFAULT_OPTIONS
    assert load_options(None) == DEFAULT_OPTIONS


def test_options_file_overrides_step_by_step_without_touching_defaults(tmp_path):
    f = tmp_path / "o.yaml"
    f.write_text("screening:\n  pause: 3\nfacet_evidence:\n  top_k: 4\nquality:\n", encoding="utf-8")
    merged = load_options(f)
    assert merged["screening"]["pause"] == 3 and merged["screening"]["max_calls"] == 600
    assert merged["facet-evidence"]["top_k"] == 4
    assert merged["quality"] == DEFAULT_OPTIONS["quality"]
    assert DEFAULT_OPTIONS["screening"]["pause"] == 0.0  # les valeurs par defaut ne sont pas modifiees


def test_comment_only_file_is_fine(tmp_path):
    f = tmp_path / "o.yaml"
    f.write_text("# rien\n", encoding="utf-8")
    assert load_options(f) == DEFAULT_OPTIONS


@pytest.mark.parametrize("text, message", [
    ("nimportequoi:\n  a: 1\n", "étape inconnue"),
    ("- liste\n", "dictionnaire"),
    ("screening: 3\n", "nom: valeur"),
    ("screening: [\n", "illisible"),
])
def test_bad_options_files_give_clear_errors(tmp_path, text, message):
    f = tmp_path / "o.yaml"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_options(f)


def test_shipped_options_file_is_valid_and_changes_nothing():
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "configs" / "run_options.yaml"
    assert path.exists()
    assert load_options(path) == DEFAULT_OPTIONS