"""Contrôles de fermeture partagés (CLI + interface) : vocabulaire par porte, PDF de G3, point jamais fermé à tort."""
import pytest

from slrresearch.core.errors import ReviewError, SLRError
from slrresearch.core.store import RunStore
from slrresearch.hitl.decisions import DecisionLog
from slrresearch.hitl.queue import ReviewQueue
from slrresearch.hitl.validation import (
    DECISIONS, allowed_decisions, close_review_item, gate_of, validate_decision,
)
from tests.download_stage_helpers import paper, setup_run
from tests.pdf_helpers import good_pdf


@pytest.fixture
def env(tmp_path):
    store = RunStore(tmp_path, "r1")
    setup_run(store, [paper("A"), paper("B")], ["include", "include"])
    queue = ReviewQueue(store.hitl_path, DecisionLog(store.run_dir / "decisions.jsonl"))
    return store, queue


def test_review_error_is_a_slr_error_so_the_cli_prints_it():
    assert issubclass(ReviewError, SLRError)


def test_each_gate_has_its_vocabulary():
    assert DECISIONS["G1"] == ("approved", "rejected")
    assert set(DECISIONS["G2"]) == {"include", "exclude"}
    assert set(DECISIONS["G3"]) == {"provided", "unavailable"}
    assert all(DECISIONS[g] == ("approved", "rejected") for g in ("G4", "G5", "G6"))
    assert allowed_decisions("G9") == () and gate_of("G3:paper:W1") == "G3"


@pytest.mark.parametrize("item,word", [("G1:protocol:main", "include"), ("G2:paper:A", "approved"), ("G3:paper:A", "approved"),
                                       ("G4:x:y", "include"), ("G5:x:y", "ok"), ("G6:synthesis:z", "provided")])
def test_word_outside_the_vocabulary_is_refused_with_the_gate_named(env, item, word):
    store, _ = env
    with pytest.raises(ReviewError) as exc:
        validate_decision(store, item, word)
    assert item.split(":")[0] in str(exc.value) and repr(word) in str(exc.value)


def test_g1_typo_does_not_close_the_item_irreversibly(env):
    store, queue = env
    queue.open_item("G1", "protocol", "main", "valider")
    with pytest.raises(ReviewError):
        close_review_item(store, queue, "G1:protocol:main", "aprouved", "moi", "ok")
    assert queue.get("G1:protocol:main").status == "open"
    closed = close_review_item(store, queue, "G1:protocol:main", " Approved ", "moi", "relu")
    assert closed.status == "closed" and closed.decision == "approved"


def test_decision_is_cleaned_for_g2_and_requires_by_and_why(env):
    store, queue = env
    queue.open_item("G2", "paper", "A", "r")
    with pytest.raises(ReviewError):
        close_review_item(store, queue, "G2:paper:A", "Include", "moi", "  ")
    assert queue.get("G2:paper:A").status == "open"
    assert close_review_item(store, queue, "G2:paper:A", "Include", "moi", "pertinent").decision == "include"


def test_unknown_item_and_already_closed_item_are_refused(env):
    store, queue = env
    with pytest.raises(ReviewError, match="inconnu"):
        close_review_item(store, queue, "G1:x:y", "approved", "moi", "ok")
    queue.open_item("G5", "evidence", "e1", "r")
    close_review_item(store, queue, "G5:evidence:e1", "rejected", "moi", "non")
    with pytest.raises(ReviewError, match="deja ferme"):
        close_review_item(store, queue, "G5:evidence:e1", "approved", "moi", "si")


def test_g3_provided_checks_the_dropped_pdf_before_closing(env):
    store, queue = env
    queue.open_item("G3", "paper", "B", "pdf")
    with pytest.raises(ReviewError, match="aucun fichier"):
        close_review_item(store, queue, "G3:paper:B", "provided", "moi", "déposé")
    assert queue.get("G3:paper:B").status == "open"
    target = store.run_dir / "documents" / "manual" / "B.pdf"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"<html>pas un pdf</html>")
    with pytest.raises(ReviewError, match="inutilisable"):
        close_review_item(store, queue, "G3:paper:B", "provided", "moi", "déposé")
    target.write_bytes(good_pdf())
    assert close_review_item(store, queue, "G3:paper:B", "provided", "moi", "déposé").decision == "provided"


def test_g3_provided_for_unknown_paper_is_refused_and_unavailable_needs_no_file(env):
    store, queue = env
    queue.open_item("G3", "paper", "ZZZ", "pdf")
    with pytest.raises(ReviewError, match="papier inconnu"):
        close_review_item(store, queue, "G3:paper:ZZZ", "provided", "moi", "x")
    assert close_review_item(store, queue, "G3:paper:ZZZ", "unavailable", "moi", "introuvable").status == "closed"


def test_closing_writes_the_decision_journal(env):
    store, queue = env
    queue.open_item("G6", "synthesis", "d1", "relire")
    close_review_item(store, queue, "G6:synthesis:d1", "approved", "rahma", "relu")
    logged = DecisionLog(store.run_dir / "decisions.jsonl").read()
    assert [(d.item_id, d.decision, d.decided_by) for d in logged] == [("G6:synthesis:d1", "approved", "rahma")]