"""Contrat de l'interface avec les VRAIS artefacts d'un run (par défaut runs/demo), sur une COPIE temporaire.

Vérifie : la vue d'ensemble lit le vrai run sans rien écrire, la page Rapport s'affiche, et les 11 phrases retirées du
fichier synthesis_exclusions.json sont relues par l'interface. Ignoré si le run est absent (autre run : SLR_CONTRACT_RUN_DIR).
Lancer : python -m pytest tests\\contract -q
"""
import os
import shutil
from pathlib import Path

import pytest

from slrresearch.core.store import RunStore
from slrresearch.ui.exclusions import list_exclusions, verified_sentences
from slrresearch.ui.overview import run_overview

EXTRA = ("hitl.jsonl", "decisions.jsonl", "synthesis_exclusions.json", "report.md", "report_draft.md", "trace.jsonl")


def run_dir() -> Path:
    return Path(os.environ.get("SLR_CONTRACT_RUN_DIR") or Path(__file__).resolve().parents[2] / "runs" / "demo")


needs_run = pytest.mark.skipif(not (run_dir() / "artifacts").is_dir(), reason="run absent (runs/demo)")


def copy_run(tmp_path) -> RunStore:
    source = run_dir()
    target = tmp_path / "runs" / source.name
    shutil.copytree(source / "artifacts", target / "artifacts")
    for name in EXTRA:
        if (source / name).exists():
            shutil.copy2(source / name, target / name)
    return RunStore(tmp_path / "runs", source.name)


@needs_run
def test_overview_of_the_real_run_is_read_only_and_matches_the_runner(tmp_path):
    store = copy_run(tmp_path)
    before = {p.name: p.stat().st_mtime for p in store.artifacts_dir.iterdir()}
    view = run_overview(store)
    assert [s.state for s in view.stages] == ["done"] * 13 and view.finished
    assert view.open_items == [] and view.report_final
    assert all(s.next_action.startswith("ignorée") for s in view.stages)
    assert {p.name: p.stat().st_mtime for p in store.artifacts_dir.iterdir()} == before  # rien n'a été écrit


@needs_run
def test_exclusions_of_the_real_run_are_read_and_not_offered_again(tmp_path):
    store = copy_run(tmp_path)
    if not (store.run_dir / "synthesis_exclusions.json").exists():
        pytest.skip("pas de synthesis_exclusions.json")
    removed = list_exclusions(store.run_dir)
    assert removed and all(e["par"] and e["raison"] for e in removed)
    offered = [s.text for s in verified_sentences(store)]
    assert offered and all(e["phrase"] not in " ".join(offered) for e in removed)


@needs_run
def test_pages_render_the_real_run(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    store = copy_run(tmp_path)
    monkeypatch.setenv("SLR_RUNS_ROOT", str(store.run_dir.parent))
    monkeypatch.chdir(tmp_path)
    app = Path(__file__).resolve().parents[2] / "app"
    for name in ("Home.py", "pages/1_Revue.py", "pages/2_Lancer.py", "pages/3_Rapport.py"):
        at = AppTest.from_file(str(app / name), default_timeout=60)
        at.session_state["current_run"] = store.run_id
        at.session_state["reviewer_name"] = "test"
        at.run()
        assert not at.exception, f"{name} : {at.exception}"