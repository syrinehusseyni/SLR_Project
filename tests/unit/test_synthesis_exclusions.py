"""Retrait de phrases par le relecteur avant G6 (aucun appel réseau)."""
import importlib.util
import json
from pathlib import Path

import pytest

from slrresearch.core.schemas.synthesis import SynthesisOutcome
from slrresearch.core.store import RunStore

# réutilise les artefacts et le faux modèle des tests de l'étape 9
_spec = importlib.util.spec_from_file_location("synthesis_fixtures", Path(__file__).with_name("test_synthesis_stage.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
prompts = base.prompts

SENTENCE = "Une autre étude ne rapporte pas ce point dans les extraits retenus."
FRAGMENT = "ne rapporte pas ce point"


@pytest.fixture
def run(tmp_path, prompts):
    """Un premier lancement terminé, en attente de G6."""
    store = RunStore(tmp_path, "run1")
    base.prepare(store)
    router = base.Router([base.good_plan()], base.ok_writers())
    ctx = base.make_ctx(store, router)
    first = base.stage(prompts).run(ctx)
    assert first.status == "waiting_human"
    return store, ctx, router, first, lambda: base.stage(prompts).run(ctx)


def _write(store, *phrases, **change):
    entries = [{"phrase": p, "raison": "non étayée", "par": "relectrice", **change} for p in phrases]
    (store.run_dir / "synthesis_exclusions.json").write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8-sig")


def _draft(store):
    return (store.run_dir / "report_draft.md").read_text(encoding="utf-8")


def test_removal_costs_no_call_and_opens_a_new_g6(run):
    store, ctx, router, first, again = run
    _write(store, FRAGMENT)
    second = again()
    outcome = store.read_artifact("synthesis", SynthesisOutcome)
    assert second.status == "waiting_human" and router.calls == 4
    assert second.review_items[0].id != first.review_items[0].id
    assert "Dont 1 phrases retirées" in second.review_items[0].reason
    assert outcome.summary.sentences_rejected == 1 and outcome.summary.partial == 1
    removed = [s for t in outcome.themes for s in t.sentences if s.status == "rejected"]
    assert [s.text for s in removed] == [SENTENCE] and "relectrice" in removed[0].problems[0]
    draft = _draft(store)
    assert SENTENCE not in draft and "1 phrase(s) retirée(s) par le relecteur" in draft
    assert "refusée(s) par le contrôle" not in draft


def test_approval_exports_report_without_removed_sentence(run):
    store, ctx, router, _, again = run
    _write(store, FRAGMENT)
    second = again()
    ctx.queue.close_item(second.review_items[0].id, "approved", "relectrice", "Relu.")
    third = again()
    final = (store.run_dir / "report.md").read_text(encoding="utf-8")
    assert third.status == "done" and router.calls == 4
    assert SENTENCE not in final and "retirée(s) par le relecteur" in final and "BROUILLON" not in final


def test_deleting_the_file_restores_the_sentence_and_the_first_g6(run):
    store, _, router, first, again = run
    _write(store, FRAGMENT)
    again()
    (store.run_dir / "synthesis_exclusions.json").unlink()
    third = again()
    assert third.review_items[0].id == first.review_items[0].id and router.calls == 4
    assert SENTENCE in _draft(store)
    assert store.read_artifact("synthesis", SynthesisOutcome).summary.sentences_rejected == 0


def test_theme_with_every_sentence_removed_becomes_an_abstention(run):
    store, _, _, _, again = run
    _write(store, "Une sensibilité de 71 % est rapportée.")
    again()
    outcome = store.read_artifact("synthesis", SynthesisOutcome)
    assert outcome.summary.abstained == 1 and "retirées par le relecteur" in _draft(store)


def test_fragment_matching_nothing_stops_without_new_g6(run):
    store, ctx, router, _, again = run
    _write(store, FRAGMENT, "une phrase qui n'existe nulle part")
    result = again()
    assert result.status == "failed" and "n'existe nulle part" in result.message
    assert len(ctx.queue.open_items("G6")) == 1 and router.calls == 4


@pytest.mark.parametrize("change", [{"raison": ""}, {"par": " "}, {"phrase": "court"}])
def test_incomplete_entry_is_refused_before_any_call(run, change):
    store, _, router, _, again = run
    _write(store, FRAGMENT, **change)
    result = again()
    assert result.status == "failed" and "synthesis_exclusions.json" in result.message and router.calls == 4


def test_matching_ignores_typography():
    from slrresearch.core.schemas.synthesis import Sentence, ThemeResult
    from slrresearch.synthesis.exclusions import apply_exclusions
    theme = ThemeResult(rq_id="RQ1", title="Thème", facet_ids=["F1"], status="written", fingerprint="f", sentences=[
        Sentence(text="L’étude arxiv‑2401‑06320 évalue le tri.", evidence_ids=["E1"],
                 status="verified", problems=[])])
    entry = {"phrase": "L'étude arxiv-2401-06320 évalue le tri", "raison": "r", "par": "p"}
    _, removed, unmatched = apply_exclusions([theme], [entry])
    assert len(removed) == 1 and unmatched == []
