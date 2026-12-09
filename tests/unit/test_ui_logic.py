"""Couche logique de l'interface (sans Streamlit) : vue d'ensemble, contexte de revue, dépôt PDF, exclusions G6."""
import importlib.util
import json
from pathlib import Path

import pytest

from slrresearch.core.schemas.protocol import QuestionsOutcome
from slrresearch.core.schemas.synthesis import SynthesisOutcome
from slrresearch.core.store import RunStore
from slrresearch.hitl.validation import close_review_item
from slrresearch.ui.exclusions import add_exclusion, list_exclusions, remove_exclusion, verified_sentences
from slrresearch.ui.overview import list_runs, open_queue, run_overview, valid_run_id
from slrresearch.ui.review import deposit_pdf, item_context
from tests.download_stage_helpers import paper, setup_run
from tests.pdf_helpers import good_pdf


# ---------------------------------------------------------------- vue d'ensemble
def test_list_runs_and_run_id_rules(tmp_path):
    assert list_runs(tmp_path / "absent") == []
    (tmp_path / "b").mkdir(); (tmp_path / "a").mkdir(); (tmp_path / "pas valide").mkdir(); (tmp_path / "f.txt").write_text("x")
    assert list_runs(tmp_path) == ["a", "b"]
    assert valid_run_id("demo_1-x") and not valid_run_id("../x") and not valid_run_id("")


def test_overview_of_an_empty_run_is_read_only_and_starts_with_questions(tmp_path):
    store = RunStore(tmp_path, "r")
    view = run_overview(store)
    assert [s.key for s in view.stages][0] == "questions" and len(view.stages) == 13
    assert all(s.state == "pending" for s in view.stages) and not view.finished
    assert view.stages[0].next_action.startswith("sera lancée")
    assert view.stages[1].next_action == "après l'étape précédente"
    assert not (store.artifacts_dir / "state.json").exists()     # lecture seule : rien n'est écrit
    assert view.open_items == [] and not view.report_final and view.warnings == []


def test_overview_shows_open_gate_and_adopted_stage(tmp_path):
    store = RunStore(tmp_path, "r")
    setup_run(store, [paper("A"), paper("B")], ["include", "pending"])
    store.write_artifact("questions", QuestionsOutcome, QuestionsOutcome(
        topic="t", status="accepted", text="RQ1. Une question assez longue ?",
        questions=[{"identifier": "RQ1", "question": "Une question assez longue ?"}]))
    open_queue(store).open_item("G2", "paper", "B", "à trancher")
    view = run_overview(store)
    rows = {s.key: s for s in view.stages}
    assert view.open_by_gate() == {"G2": 1} and rows["screening"].open_items == 1
    assert rows["questions"].state == "done"   # artefact présent, aucun point ouvert : « adoptée » comme dans le runner
    assert rows["protocol"].next_action.startswith("sera lancée") and rows["search"].next_action == "après l'étape précédente"


def test_stale_final_report_is_flagged_when_synthesis_is_not_done(tmp_path):
    store = RunStore(tmp_path, "r")
    (store.run_dir / "report.md").write_text("ancien", encoding="utf-8")
    view = run_overview(store)
    assert view.report_final and any("report.md" in w for w in view.warnings)


# ---------------------------------------------------------------- contexte de revue et dépôt de PDF
def test_item_context_g2_and_g3_show_the_paper_and_the_expected_pdf_path(tmp_path):
    store = RunStore(tmp_path, "r")
    setup_run(store, [paper("A", abstract="Un résumé."), paper("B")], ["pending", "include"])
    queue = open_queue(store)
    g2 = item_context(store, queue.open_item("G2", "paper", "A", "désaccord"))
    labels = dict(g2.lines)
    assert labels["Résumé"] == "Un résumé." and "Règles (agent A)" in labels and "Motif d'escalade" in labels
    g3 = item_context(store, queue.open_item("G3", "paper", "B", "pdf"))
    assert g3.paper_id == "B" and g3.pdf_target.endswith("B.pdf") and "manual" in g3.pdf_target


def test_item_context_never_crashes_on_missing_artifacts(tmp_path):
    store = RunStore(tmp_path, "r")
    item = open_queue(store).open_item("G4", "quality", "x", "doute")
    ctx = item_context(store, item)
    assert dict(ctx.lines)["Pourquoi une revue"] == "doute"
    assert item_context(store, open_queue(store).open_item("G2", "paper", "ZZ", "r")).lines[0][0] == "Pourquoi une revue"


def test_deposit_pdf_keeps_only_usable_files_and_g3_can_then_close(tmp_path):
    store = RunStore(tmp_path, "r")
    setup_run(store, [paper("B")], ["include"])
    queue = open_queue(store)
    queue.open_item("G3", "paper", "B", "pdf")
    target = store.run_dir / "documents" / "manual" / "B.pdf"
    assert "inconnu" in deposit_pdf(store, "ZZ", b"x")
    assert "PDF" in deposit_pdf(store, "B", b"<html>login</html>")
    assert not target.exists()                                  # un mauvais fichier n'est pas gardé
    assert deposit_pdf(store, "B", good_pdf()) == "" and target.is_file()
    good = target.read_bytes()
    assert deposit_pdf(store, "B", b"%PDF-1.4 casse") != ""
    assert target.read_bytes() == good                          # le bon fichier précédent est rétabli
    assert close_review_item(store, queue, "G3:paper:B", "provided", "moi", "déposé").status == "closed"


# ---------------------------------------------------------------- exclusions G6 (intégration avec la vraie étape)
_spec = importlib.util.spec_from_file_location("synthesis_fixtures", Path(__file__).with_name("test_synthesis_stage.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
prompts = base.prompts

TARGET = "Une autre étude ne rapporte pas ce point dans les extraits retenus."


@pytest.fixture
def g6(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    base.prepare(store)
    router = base.Router([base.good_plan()], base.ok_writers())
    ctx = base.make_ctx(store, router)
    assert base.stage(prompts).run(ctx).status == "waiting_human"
    return store, ctx, router, lambda: base.stage(prompts).run(ctx)


def test_ui_exclusion_is_applied_by_the_real_synthesis_stage_without_llm_call(g6):
    store, ctx, router, again = g6
    sentences = verified_sentences(store)
    assert TARGET in [s.text for s in sentences]
    chosen = next(s for s in sentences if s.text == TARGET)
    add_exclusion(store.run_dir, chosen.text, "non étayée", "relectrice")
    assert list_exclusions(store.run_dir) == [{"phrase": TARGET, "raison": "non étayée", "par": "relectrice"}]
    calls = router.calls
    second = again()
    assert second.status == "waiting_human" and router.calls == calls
    assert TARGET not in [s.text for s in verified_sentences(store)]
    assert store.read_artifact("synthesis", SynthesisOutcome).summary.sentences_rejected == 1
    remove_exclusion(store.run_dir, 0)
    assert list_exclusions(store.run_dir) == []
    again()
    assert TARGET in [s.text for s in verified_sentences(store)]       # effacer l'entrée rétablit la phrase


def test_invalid_exclusion_is_refused_and_the_file_is_left_unchanged(tmp_path):
    run_dir = tmp_path
    add_exclusion(run_dir, "une phrase assez longue pour passer", "raison", "moi")
    before = (run_dir / "synthesis_exclusions.json").read_bytes()
    for phrase, why, by in (("court", "r", "m"), ("une autre phrase assez longue ici", " ", "m"),
                            ("une autre phrase assez longue ici", "r", "")):
        with pytest.raises(ValueError):
            add_exclusion(run_dir, phrase, why, by)
    assert (run_dir / "synthesis_exclusions.json").read_bytes() == before
    with pytest.raises(ValueError):
        remove_exclusion(run_dir, 5)
    assert json.loads(before.decode("utf-8"))[0]["par"] == "moi"


def test_verified_sentences_is_empty_without_synthesis(tmp_path):
    assert verified_sentences(RunStore(tmp_path, "r")) == []