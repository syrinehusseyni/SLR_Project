"""Commande `run` du CLI : vrais stages questions/protocol avec faux LLM, aucun reseau."""
import json

from cli import main
from slrresearch.core.schemas.run import RunState
from slrresearch.core.store import RunStore
from tests.fakes import FakeLLM
from tests.unit.test_protocol_stage import CONCEPTS, CRITERIA, FACETS, Q_TEXT


def run_cli(tmp_path, *args, fake=None):
    fake = fake or FakeLLM([])
    argv = ["--root", str(tmp_path), *args]
    return main(argv, make_model=lambda settings, role: fake), fake


def opts(tmp_path):
    return ["--options", str(tmp_path / "pas_de_fichier.yaml")]


def test_run_stops_at_g1_then_resumes_without_new_llm_calls(tmp_path, capsys):
    fake = FakeLLM([Q_TEXT, CONCEPTS, CRITERIA, FACETS])
    base = ["run", "--run-id", "demo", "--topic", "LLM et screening", "--until", "protocol", *opts(tmp_path)]

    code, _ = run_cli(tmp_path, *base, fake=fake)
    out = capsys.readouterr().out
    assert code == 2 and "G1:protocol:main" in out and "EN ATTENTE" in out
    calls_after_first = fake.calls
    assert calls_after_first == 4

    assert run_cli(tmp_path, "close", "--run-id", "demo", "--item", "G1:protocol:main", "--decision", "approved",
                   "--by", "moi", "--why", "relu", fake=fake)[0] == 0
    code, _ = run_cli(tmp_path, *base, fake=fake)
    out = capsys.readouterr().out
    assert code == 0 and "Terminé" in out
    assert fake.calls == calls_after_first  # la reprise reutilise les artefacts : 0 appel LLM

    state = RunStore(tmp_path, "demo").read_artifact("state", RunState)
    assert state.topic == "LLM et screening"
    assert {k: v.state for k, v in state.stages.items()} == {"questions": "done", "protocol": "done"}
    events = [json.loads(l)["event"] for l in (tmp_path / "demo" / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "step_started" in events and "run_stopped" in events

    # troisieme lancement : tout est deja fait, rien ne tourne
    code, _ = run_cli(tmp_path, *base, fake=fake)
    assert code == 0 and "ignorée" in capsys.readouterr().out and fake.calls == calls_after_first


def test_dry_run_calls_nothing_and_writes_nothing(tmp_path, capsys):
    fake = FakeLLM([])
    code, _ = run_cli(tmp_path, "run", "--run-id", "demo", "--topic", "x", "--dry-run", *opts(tmp_path), fake=fake)
    out = capsys.readouterr().out
    assert code == 0 and fake.calls == 0 and "SERAIT LANCÉE" in out and "aucun appel LLM" in out
    assert not (tmp_path / "demo" / "artifacts" / "state.json").exists()
    assert not (tmp_path / "demo" / "artifacts" / "questions.json").exists()


def test_run_without_topic_fails_clearly_when_questions_must_run(tmp_path, capsys):
    code, fake = run_cli(tmp_path, "run", "--run-id", "demo", "--until", "questions", *opts(tmp_path))
    assert code == 1 and "--topic" in capsys.readouterr().out and fake.calls == 0


def test_unknown_step_and_bad_combination_are_errors(tmp_path, capsys):
    assert run_cli(tmp_path, "run", "--run-id", "demo", "--only", "nope", *opts(tmp_path))[0] == 1
    assert "etape inconnue" in capsys.readouterr().out
    assert run_cli(tmp_path, "run", "--run-id", "demo", "--only", "search", "--from", "quality", *opts(tmp_path))[0] == 1
    assert "--only" in capsys.readouterr().out


def test_bad_options_file_is_a_clear_error(tmp_path, capsys):
    bad = tmp_path / "o.yaml"
    bad.write_text("nimportequoi:\n  a: 1\n", encoding="utf-8")
    assert run_cli(tmp_path, "run", "--run-id", "demo", "--topic", "x", "--dry-run", "--options", str(bad))[0] == 1
    assert "étape inconnue" in capsys.readouterr().out