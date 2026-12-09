"""Orchestrateur avec le VRAI LLM du .env : questions -> protocole -> porte G1 -> reprise. Quelques appels LLM.
Lancer : python -m pytest -m live tests/live/test_run_live.py -v -s
"""
import pytest

from slrresearch.core.config import load_settings
from slrresearch.core.schemas.run import RunState
from slrresearch.orchestrator.pipeline import select_steps
from slrresearch.orchestrator.runner import EXIT_DONE, EXIT_WAITING, Runner
from slrresearch.orchestrator.stages import build_builders, load_options

TOPIC = ("Utilisation des grands modèles de langage (LLM) pour automatiser le screening titre/résumé "
         "dans les revues systématiques de la littérature")


@pytest.mark.live
def test_runner_with_real_llm_until_protocol(store):
    settings = load_settings()
    options = load_options(None)
    options["questions"]["topic"] = TOPIC
    options["protocol"]["year_from"] = 2018
    lines: list[str] = []
    runner = Runner(store, settings, build_builders(env={}), options, out=lines.append)
    steps = select_steps(until_key="protocol")

    first = runner.run(steps, topic=TOPIC)
    print("\n--- 1er lancement ---\n" + "\n".join(lines))
    assert first.exit_code == EXIT_WAITING and runner.queue.has_open("G1")

    runner.queue.close_item("G1:protocol:main", "approved", "test live", "approbation automatique du test live")
    lines.clear()
    second = runner.run(steps, topic=TOPIC)
    print("\n--- 2e lancement (apres G1) ---\n" + "\n".join(lines))
    assert second.exit_code == EXIT_DONE

    state = store.read_artifact("state", RunState)
    print("\netat :", {key: value.state for key, value in state.stages.items()})
    assert {key: value.state for key, value in state.stages.items()} == {"questions": "done", "protocol": "done"}