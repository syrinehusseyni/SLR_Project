"""Étape 9, lot 1 : flux PRISMA, tableau des études et profil qualité (sans réseau, sans LLM)."""
from types import SimpleNamespace as NS

from slrresearch.core.schemas.facet_matrix import FacetMatrixOutcome
from slrresearch.core.schemas.facet_plan import FacetPlanOutcome
from slrresearch.core.schemas.quality import QualityAssessment, QualityOutcome, QualityPaper, QualitySummary
from slrresearch.core.schemas.synthesis import PrismaFlow
from slrresearch.synthesis.prisma import build_prisma, render_prisma_markdown
from slrresearch.synthesis.tables import (
    build_quality_profile, build_study_table, render_quality_profile_markdown, render_study_table_markdown,
)

H = "a" * 64
CATEGORIES = ["design", "metrics", "models", "data", "parameters", "results", "risks_limits", "methodology"]


def _plan() -> FacetPlanOutcome:
    sources = [{"facet_id": f"F{i}", "rq_id": "RQ1", "original_label": f"Facette {i}",
                "original_description": "d", "category": c} for i, c in enumerate(CATEGORIES, start=1)]
    facets = [{"id": c, "label": f"Cat {c}", "description": "description", "query_en": "query text",
               "blocking": i == 0, "source_facet_ids": [f"F{i + 1}"], "rq_ids": ["RQ1"]}
              for i, c in enumerate(CATEGORIES)]
    return FacetPlanOutcome(version="v", protocol_sha256=H, gate_id="G1:protocol:main",
                            source_facets=sources, facets=facets)


def _cell(paper, number, status, value="", page=None):
    return {"paper_id": paper, "facet_id": f"F{number}", "rq_id": "RQ1", "category": CATEGORIES[number - 1],
            "blocking": False, "status": status, "evidence_status": status if status != "contradictory" else "found",
            "value": value, "page": page}


def _matrix() -> FacetMatrixOutcome:
    papers = [
        {"paper_id": "P1", "cells": [_cell("P1", 1, "found", "Étude | contrôlée\navec saut de ligne", 3),
                                     _cell("P1", 2, "not_reported"), _cell("P1", 3, "contradictory", "x")]},
        {"paper_id": "P2", "cells": [_cell("P2", 1, "found", "y" * 300, 5)]},
    ]
    rows = [c for p in papers for c in p["cells"]]
    summary = {"papers": 2, "cells": len(rows), "found": 2, "not_reported": 1, "missing": 0, "contradictory": 1,
               "blocking_missing": 0}
    return FacetMatrixOutcome(version="v", plan_hash=H, papers=papers, summary=summary)


def _assessment(cid, rating, status, **extra):
    return QualityAssessment(criterion_id=cid, rating=rating, confidence=0.9, status=status, **extra)


def _quality() -> QualityOutcome:
    p1 = QualityPaper(paper_id="P1", fingerprint=H, status="waiting_human", assessments=[
        _assessment("Q1", "yes", "accepted"),
        _assessment("Q2", "partial", "human_review"),
        _assessment("Q3", "no", "rejected", reviewer="moi"),
        _assessment("Q4", None, "llm_error"),
        _assessment("Q5", "not_reported", "accepted", reviewer="moi"),
    ])
    items = p1.assessments
    ratings = {r: sum(i.rating == r for i in items) for r in ("yes", "partial", "no", "not_reported")}
    summary = QualitySummary(papers=1, complete=0, waiting_human=1, incomplete=0, rejected=0, assessments=5,
                             accepted=2, human_review=1, rejected_items=1, llm_errors=1, ratings=ratings,
                             llm_calls=0, tokens=0)
    return QualityOutcome(version="v", rubric_version="r", judge_model="m", plan_hash=H, papers=[p1], summary=summary)


def test_study_table_uses_plan_columns_and_marks_every_status():
    table = build_study_table(_matrix(), _plan())
    assert table.columns == [f"F{i}" for i in range(1, 9)]
    text = render_study_table_markdown(table, max_value_chars=40)
    lines = text.splitlines()
    assert lines[0].startswith("| Étude | F1 · Facette 1 |")
    p1 = next(line for line in lines if line.startswith("| P1 "))
    assert "non rapporté" in p1 and "contradictoire" in p1 and "[p. 3]" in p1
    assert "\\|" in p1 and "\n" not in p1                      # le « | » du texte est échappé
    p2 = next(line for line in lines if line.startswith("| P2 "))
    assert "…" in p2 and "—" in p2                             # valeur coupée ; cellule absente
    assert all(line.count("|") - line.count("\\|") == lines[0].count("|") for line in lines)


def test_quality_profile_gives_no_rating_to_unreviewed_items():
    profile = build_quality_profile(_quality())
    cells = {c.criterion_id: c for c in profile.rows[0].cells}
    assert cells["Q1"].usable and cells["Q1"].rating == "yes"
    assert cells["Q5"].usable and cells["Q5"].rating == "not_reported"
    for cid in ("Q2", "Q3", "Q4"):                              # G4 ouvert, rejeté, erreur : pas de note
        assert not cells[cid].usable and cells[cid].rating is None
    assert profile.unusable == 3
    text = render_quality_profile_markdown(profile)
    assert "à valider (G4)" in text and "rejeté (G4)" in text and "erreur" in text
    assert "pas additionnées" in text and "3 critères ne sont pas utilisables" in text
    assert "en attente de revue G4 : 1" in text and "rejetés en revue G4 : 1" in text and "en erreur : 1" in text


def _artifacts(**over):
    base = dict(
        search=NS(summary=NS(retrieved=100, duplicates_removed=30, unique=70)),
        screening=NS(summary=NS(total=70, included=13, excluded=57, pending=0)),
        documents=NS(summary=NS(total=13, downloaded=10, manual_required=1, unavailable=2)),
        extraction=NS(summary=NS(total=10, extracted=10, failed=0, skipped_unavailable=3)),
        quality=NS(summary=NS(papers=10, complete=2, waiting_human=8, incomplete=0, rejected=0)),
    )
    base.update(over)
    return base


def test_prisma_counts_come_from_the_artifacts_and_are_consistent():
    flow = build_prisma(**_artifacts())
    assert (flow.identified, flow.unique, flow.included, flow.reports_not_obtained) == (100, 70, 13, 3)
    assert flow.quality_appraised == 10 and flow.quality_waiting_review == 8
    assert flow.warnings == []
    assert "| Rapports non obtenus | 3 |" in render_prisma_markdown(flow)


def test_prisma_reports_inconsistencies_instead_of_hiding_them():
    flow = build_prisma(**_artifacts(
        search=NS(summary=NS(retrieved=100, duplicates_removed=30, unique=65)),
        screening=NS(summary=NS(total=65, included=13, excluded=50, pending=2)),
        quality=NS(summary=NS(papers=9, complete=9, waiting_human=0, incomplete=0, rejected=0))))
    joined = " ".join(flow.warnings)
    assert "doublons" in joined and "encore ouvertes" in joined and "9 articles évalués pour 10" in joined
    assert "Écarts à expliquer" in render_prisma_markdown(flow)


def test_prisma_does_not_warn_when_pdfs_are_missing_for_some_included_studies():
    """Cas réel du run demo : 20 inclus, 13 PDF extraits, 7 sans PDF. Ce n'est pas un écart à signaler."""
    flow = build_prisma(**_artifacts(
        screening=NS(summary=NS(total=70, included=20, excluded=50, pending=0)),
        documents=NS(summary=NS(total=20, downloaded=13, manual_required=0, unavailable=7)),
        extraction=NS(summary=NS(total=13, extracted=13, failed=0, skipped_unavailable=7)),
        quality=NS(summary=NS(papers=13, complete=2, waiting_human=10, incomplete=1, rejected=0))))
    assert flow.warnings == []

def test_prisma_without_quality_artifact():
    flow = build_prisma(**_artifacts(quality=None))
    assert isinstance(flow, PrismaFlow) and flow.quality_appraised == 0