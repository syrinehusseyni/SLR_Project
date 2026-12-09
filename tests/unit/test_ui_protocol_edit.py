"""Édition du protocole depuis l'interface (remplace l'édition manuelle de protocol.json), tant que G1 est ouverte."""
import importlib.util
from pathlib import Path

import pytest

from slrresearch.core.errors import ReviewError
from slrresearch.core.schemas.protocol_plan import Protocol
from slrresearch.core.trace import Trace
from slrresearch.hitl.validation import close_review_item
from slrresearch.protocol.stage import ProtocolStage
from slrresearch.ui.overview import open_queue
from slrresearch.ui.protocol_edit import GATE_ITEM, apply_protocol_edits, read_protocol

_spec = importlib.util.spec_from_file_location("protocol_fixtures", Path(__file__).with_name("test_protocol_stage.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


@pytest.fixture
def g1(store):
    base.write_questions(store)
    ctx, fake = base.make_ctx(store, [base.CONCEPTS, base.CRITERIA, base.FACETS, base.CONCEPTS])
    assert ProtocolStage(year_from=2018).run(ctx).status == "waiting_human"
    return store, open_queue(store), ctx


def test_facet_blocking_and_criterion_are_changed_validated_and_traced(g1):
    store, queue, _ = g1
    before = read_protocol(store)
    assert before.facets[0].blocking is True
    changes = apply_protocol_edits(store, queue, "rahma", "peu d'études rapportent cette métrique",
                                   facets={"F1": {"blocking": False}}, criteria={"I1": "L'étude évalue un LLM pour la sélection d'articles"})
    after = read_protocol(store)
    assert after.facets[0].blocking is False and after.facets[1].blocking == before.facets[1].blocking
    assert after.criteria.inclusion[0].text == "L'étude évalue un LLM pour la sélection d'articles"
    assert changes == ["F1 : bloquante → non bloquante", "I1 : texte modifié"]
    event = [e for e in Trace(store.trace_path).read() if e["event"] == "edited_by_human"][-1]
    assert event["data"]["by"] == "rahma" and event["data"]["changes"] == changes and "métrique" in event["data"]["why"]
    assert store.artifact_path("protocol").with_suffix(".json.bak").exists() or list(store.artifacts_dir.glob("protocol*.bak*"))


def test_concept_terms_edit_is_rebuilt_into_queries_when_g1_is_approved(g1):
    store, queue, ctx = g1
    apply_protocol_edits(store, queue, "rahma", "ajout d'un synonyme", concepts={"C1": {"terms": ["task automation", "study selection"]}})
    assert read_protocol(store).concepts[0].terms == ["task automation", "study selection"]
    close_review_item(store, queue, GATE_ITEM, "approved", "rahma", "relu")
    assert ProtocolStage(year_from=2018).run(ctx).status == "done"
    assert "task automation" in " ".join(q.query for q in read_protocol(store).search_plan.queries)


def test_invalid_edit_is_refused_and_nothing_is_written(g1):
    store, queue, _ = g1
    raw = store.artifact_path("protocol").read_bytes()
    with pytest.raises(ReviewError, match="invalide"):
        apply_protocol_edits(store, queue, "rahma", "test", concepts={"C1": {"terms": ["seul"]}})
    with pytest.raises(ReviewError, match="invalide"):
        apply_protocol_edits(store, queue, "rahma", "test", criteria={"I1": "court"})
    assert store.artifact_path("protocol").read_bytes() == raw
    assert not [e for e in Trace(store.trace_path).read() if e["event"] == "edited_by_human"]


def test_who_why_unknown_ids_and_no_change_are_refused(g1):
    store, queue, _ = g1
    with pytest.raises(ReviewError, match="nom"):
        apply_protocol_edits(store, queue, " ", "x", facets={"F1": {"blocking": False}})
    with pytest.raises(ReviewError, match="justification"):
        apply_protocol_edits(store, queue, "moi", "  ", facets={"F1": {"blocking": False}})
    with pytest.raises(ReviewError, match="inconnue"):
        apply_protocol_edits(store, queue, "moi", "x", facets={"F99": {"blocking": False}})
    with pytest.raises(ReviewError, match="inconnu"):
        apply_protocol_edits(store, queue, "moi", "x", criteria={"I99": "un texte assez long"})
    with pytest.raises(ReviewError, match="aucun changement"):
        apply_protocol_edits(store, queue, "moi", "x", facets={"F1": {"blocking": True}})


def test_editing_is_refused_once_g1_is_closed_or_absent(g1, tmp_path):
    store, queue, _ = g1
    close_review_item(store, queue, GATE_ITEM, "approved", "moi", "ok")
    with pytest.raises(ReviewError, match="porte G1 est ouverte"):
        apply_protocol_edits(store, queue, "moi", "x", facets={"F1": {"blocking": False}})


# ---------------------------------------------------------------- page Revue
APP = Path(__file__).resolve().parents[2] / "app"


def open_review_page(store, monkeypatch, reviewer="rahma"):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("SLR_RUNS_ROOT", str(store.run_dir.parent))
    monkeypatch.chdir(store.run_dir.parent)
    at = AppTest.from_file(str(APP / "pages" / "1_Revue.py"), default_timeout=30)
    at.session_state["current_run"] = store.run_id
    at.session_state["reviewer_name"] = reviewer
    return at.run()


def test_review_page_edits_the_protocol_from_the_interface(g1, monkeypatch):
    store, queue, _ = g1
    at = open_review_page(store, monkeypatch)
    assert not at.exception
    at.checkbox(key="pf_show").check().run()
    at.checkbox(key="pf_b_F1").uncheck()
    at.text_input(key="pf_why").set_value("peu d'études rapportent cette métrique")
    next(b for b in at.button if b.label == "Enregistrer les modifications").click().run()
    assert not at.exception
    assert read_protocol(store).facets[0].blocking is False
    assert any("F1 : bloquante → non bloquante" in s.value for s in at.success)


def test_review_page_refuses_a_protocol_edit_without_reason_or_with_invalid_terms(g1, monkeypatch):
    store, queue, _ = g1
    raw = store.artifact_path("protocol").read_bytes()
    at = open_review_page(store, monkeypatch)
    at.checkbox(key="pf_show").check().run()
    at.checkbox(key="pf_b_F1").uncheck()
    next(b for b in at.button if b.label == "Enregistrer les modifications").click().run()
    assert any("justification" in e.value for e in at.error)
    at.text_input(key="pf_why").set_value("test")
    at.text_area(key="pf_kt_C1").set_value("un seul terme")
    next(b for b in at.button if b.label == "Enregistrer les modifications").click().run()
    assert any("invalide" in e.value for e in at.error)
    assert store.artifact_path("protocol").read_bytes() == raw


def test_review_page_hides_the_editor_once_g1_is_closed(g1, monkeypatch):
    store, queue, _ = g1
    close_review_item(store, queue, GATE_ITEM, "approved", "rahma", "relu")
    at = open_review_page(store, monkeypatch)
    assert not at.exception and not at.checkbox