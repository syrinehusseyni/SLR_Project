"""Identifiants d'étude écrits avec des tirets typographiques par le writer (aucun appel réseau)."""
import pytest

from slrresearch.core.schemas.synthesis import EvidenceItem
from slrresearch.synthesis.citation_check import check_sentences

P, Q = "arxiv-2401-06320", "arxiv-2512-11261"


def _items():
    def make(evidence_id, paper):
        return EvidenceItem(evidence_id=evidence_id, paper_id=paper, facet_id="F1", rq_id="RQ1", category="data",
                            label="Données", kind="found", value="39 sujets", quote="39 review topics",
                            chunk_id=f"{paper}_p1_c1", page=1)
    return {"E1": make("E1", P), "E2": make("E2", Q)}


def _check(text, ids):
    return check_sentences([{"text": text, "evidence_ids": ids}], _items(), {P, Q})[0]


@pytest.mark.parametrize("dash", ["-", "‐", "‑", "‒", "–", "−"])
def test_paper_id_with_any_dash_is_not_read_as_numbers(dash):
    text = f"L'étude {P.replace('-', dash)} porte sur 39 sujets."
    result = _check(text, ["E1"])
    assert result.status == "verified", result.problems
    assert result.text == text                      # la phrase affichée n'est pas modifiée


def test_named_but_not_cited_is_detected_with_typographic_dashes():
    result = _check(f"L'étude {Q.replace('-', chr(0x2011))} porte sur 39 sujets.", ["E1"])
    assert result.status == "rejected" and f"nommée mais non citée : {Q}" in " ".join(result.problems)


def test_fabricated_number_is_still_rejected():
    result = _check(f"L'étude {P.replace('-', chr(0x2011))} porte sur 40 sujets.", ["E1"])
    assert result.status == "rejected" and result.problems == ["nombre absent des preuves citées : 40"]
