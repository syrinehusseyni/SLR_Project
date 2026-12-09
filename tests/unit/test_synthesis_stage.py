"""Étape 9, lot 2 : plan validé, preuves autorisées, citations contrôlées, porte G6 (aucun appel réseau)."""
import json

import pytest

from slrresearch.core.config import Settings
from slrresearch.core.contract import build_context
from slrresearch.core.schemas.documents import (
    DocumentRecord, DocumentsOutcome, DocumentsSummary, DownloadLimits,
)
from slrresearch.core.schemas.extraction import (
    ExtractedPaperEntry, ExtractionLimits, ExtractionOutcome, ExtractionSummary,
)
from slrresearch.core.schemas.facet_matrix import (
    FacetMatrixCell, FacetMatrixOutcome, FacetMatrixPaper, FacetMatrixSummary,
)
from slrresearch.core.schemas.facet_plan import CanonicalFacet, FacetPlanOutcome, FacetPlanSource
from slrresearch.core.schemas.papers import Paper
from slrresearch.core.schemas.screening import (
    AgreementStats, RuleVerdict, ScreeningOutcome, ScreeningRecord, ScreeningSummary,
)
from slrresearch.core.schemas.search import QueryRun, SearchOutcome, SearchSummary
from slrresearch.core.schemas.synthesis import EvidenceItem, SynthesisOutcome, SynthesisPlan
from slrresearch.core.store import RunStore
from slrresearch.synthesis.citation_check import check_sentences, numbers_in, render_citations
from slrresearch.synthesis.evidence_pack import build_evidence_pack
from slrresearch.synthesis.plan_validation import fallback_plan, validate_plan
from slrresearch.synthesis.stage import SynthesisStage

H = "a" * 64
A, B = "paper-aaaa", "paper-bbbb"
CATEGORIES = ["design", "metrics", "models", "data", "parameters", "results", "risks_limits", "methodology"]
RQ_OF = {n: ("RQ1" if n <= 4 else "RQ2") for n in range(1, 9)}
QUESTIONS = {"RQ1": "Comment les LLM aident-ils le screening ?", "RQ2": "Quels risques et limites ?"}


class Router:
    """Faux modèle : répond au planner et au writer selon le contenu du prompt ; compte les appels."""

    def __init__(self, plans, writers):
        self.plans, self.writers, self.calls = list(plans), dict(writers), 0

    def invoke(self, prompt):
        self.calls += 1
        if "plan the sections" in prompt:
            return self.plans.pop(0)
        context = json.loads(prompt.split("Input:\n", 1)[1])
        if context["theme"] not in self.writers:     # thème non scripté : une phrase factuelle sur la première preuve
            return sentences(("Description factuelle.", [context["evidence"][0]["evidence_id"]]))
        return self.writers[context["theme"]].pop(0)


def good_plan():
    return json.dumps({"sections": [
        {"rq_id": "RQ1", "themes": [{"title": "Conception et données", "facet_ids": ["F1", "F2"]},
                                    {"title": "Modèles et mesures", "facet_ids": ["F3", "F4"]}]},
        {"rq_id": "RQ2", "themes": [{"title": "Résultats et limites", "facet_ids": ["F5", "F6", "F7", "F8"]}]}]})


def sentences(*pairs):
    return json.dumps({"abstain": False, "reason": "", "sentences": [{"text": t, "evidence_ids": e} for t, e in pairs]})


def ok_writers():
    return {
        "Conception et données": [sentences((f"L'étude {A} évalue 120 articles.", ["E1"]),
                                            ("Une autre étude ne rapporte pas ce point dans les extraits retenus.", ["E10"]))],
        "Modèles et mesures": [sentences(("Les modèles sont décrits.", ["E3", "E4"]))],
        "Résultats et limites": [sentences(("Une sensibilité de 71 % est rapportée.", ["E6"]))],
    }


def cell(paper, number, status="found"):
    found = status == "found"
    return FacetMatrixCell(
        paper_id=paper, facet_id=f"F{number}", rq_id=RQ_OF[number], category=CATEGORIES[number - 1], blocking=False,
        status=status, evidence_status=status,
        value=(f"Évaluation sur 120 articles" if number == 1 else f"Valeur {number}, sensibilité 71 %" if number == 6
               else f"Valeur {number}") if found else "",
        quote=(f"We screened 120 articles." if number == 1 else f"Sensitivity of 71%." if number == 6
               else f"Quote {number}.") if found else "",
        chunk_id=f"{paper}_p2_c1" if found else "", page=2 if found else None)


def prepare(store, missing=False):
    sources = [FacetPlanSource(facet_id=f"F{n}", rq_id=RQ_OF[n], original_label=f"Facette {n}",
                               original_description="d", category=CATEGORIES[n - 1]) for n in range(1, 9)]
    facets = [CanonicalFacet(id=c, label=f"Cat {c}", description="description", query_en="query text", blocking=False,
                             source_facet_ids=[f"F{i + 1}"], rq_ids=[RQ_OF[i + 1]]) for i, c in enumerate(CATEGORIES)]
    plan = FacetPlanOutcome(version="v", protocol_sha256=H, gate_id="G1:facet_plan:t", source_facets=sources, facets=facets)
    papers = []
    for paper in (A, B):
        cells = [cell(paper, n, "not_reported" if (paper == B and n == 2) else "found") for n in range(1, 9)]
        if missing and paper == B:
            cells[3] = cell(paper, 4, "missing")
        papers.append(FacetMatrixPaper(paper_id=paper, cells=cells))
    rows = [c for p in papers for c in p.cells]
    matrix = FacetMatrixOutcome(version="v", plan_hash=H, papers=papers, summary=FacetMatrixSummary(
        papers=2, cells=len(rows), found=sum(c.status == "found" for c in rows),
        not_reported=sum(c.status == "not_reported" for c in rows), missing=sum(c.status == "missing" for c in rows),
        contradictory=0, blocking_missing=0))
    search = SearchOutcome(
        runs=[QueryRun(source="openalex", query_param="q", query="q", status="ok", retrieved=2)],
        papers=[Paper(id=p, title=f"Titre {p}", authors=["Ada Test"], year=2024, doi=f"10.1/{p}", source="openalex")
                for p in (A, B)],
        found_in={A: ["openalex"], B: ["openalex"]},
        summary=SearchSummary(per_source={"openalex": 2}, retrieved=2, duplicates_removed=0, unique=2, without_abstract=0))
    screening = ScreeningOutcome(
        topic="t", prompt="p", fingerprint="f", min_confidence=0.5,
        records=[ScreeningRecord(paper_id=p, title="t", rule=RuleVerdict(paper_id=p, decision="include", reasons=["r"]),
                                 llm_status="not_run", final="include", origin="rule") for p in (A, B)],
        summary=ScreeningSummary(total=2, included=2, excluded=0, pending=0, by_origin={"rule": 2}, without_abstract=0,
                                 llm_failures=0, agreement=AgreementStats(n=0, agreed=0)))
    documents = DocumentsOutcome(
        limits=DownloadLimits(max_mb=1, max_http_calls=0, pause=0, min_title_coverage=0.5, min_chars_per_page=10),
        records=[DocumentRecord(paper_id=p, status="downloaded", pdf_path="x.pdf", sha256="s", has_text_layer=True)
                 for p in (A, B)],
        summary=DocumentsSummary(total=2, downloaded=2, manual_required=0, unavailable=0, by_resolver={"openalex_oa": 2}))
    extraction = ExtractionOutcome(
        limits=ExtractionLimits(chunk_size=500, chunk_overlap=0, min_chars_per_page=0, cleaning="t"),
        papers=[ExtractedPaperEntry(paper_id=p, status="extracted", file=f"extraction/{p}.json", source_sha256="s",
                                    total_pages=1, pages_read=1, chars=10, chunks=1) for p in (A, B)],
        summary=ExtractionSummary(total=2, extracted=2, failed=0, chunks=2, skipped_unavailable=0))
    for name, schema, data in (("facet_plan", FacetPlanOutcome, plan), ("facet_matrix", FacetMatrixOutcome, matrix),
                               ("search", SearchOutcome, search), ("screening", ScreeningOutcome, screening),
                               ("documents", DocumentsOutcome, documents), ("extraction", ExtractionOutcome, extraction)):
        store.write_artifact(name, schema, data)
    store.artifact_path("questions").write_text(json.dumps({"topic": "LLM et screening", "questions": [
        {"identifier": k, "question": v} for k, v in QUESTIONS.items()]}, ensure_ascii=False), encoding="utf-8")
    return plan, matrix


def make_ctx(store, router):
    settings = Settings.from_env({"LLM_PROVIDER": "groq", "GROQ_MODEL": "m"})
    return build_context(store, settings, make_model=lambda _s, _r: router)


@pytest.fixture
def prompts(tmp_path):
    folder = tmp_path / "prompts"
    folder.mkdir()
    (folder / "synthesis_planner.txt").write_text("You plan the sections.\nInput:\n{{context}}", encoding="utf-8")
    (folder / "synthesis_writer.txt").write_text("You write one theme.\nInput:\n{{context}}", encoding="utf-8")
    return folder


def stage(prompts, **kw):
    return SynthesisStage(pause=0, prompt_dir=prompts, **kw)


# -- unités : preuves, plan, citations --------------------------------------------------------------------------------

def test_evidence_pack_keeps_only_citable_cells():
    plan, matrix = prepare_plan_matrix_only()
    pack = build_evidence_pack(matrix, plan)
    assert [i.evidence_id for i in pack][:2] == ["E1", "E2"] and len(pack) == 16
    assert {i.kind for i in pack} == {"found", "not_reported"}
    assert all(i.quote and i.page for i in pack if i.kind == "found")


def prepare_plan_matrix_only():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        return prepare(RunStore(Path(tmp), "x"))


def test_validate_plan_catches_every_kind_of_mistake():
    plan, matrix = prepare_plan_matrix_only()
    pack = build_evidence_pack(matrix, plan)
    good = SynthesisPlan.model_validate({"source": "llm", "sections": json.loads(good_plan())["sections"]})
    assert validate_plan(good, plan, pack) == []
    bad = SynthesisPlan.model_validate({"source": "llm", "sections": [
        {"rq_id": "RQ1", "themes": [{"title": "Un thème", "facet_ids": ["F1", "F5"]},
                                    {"title": "Autre thème", "facet_ids": ["F1"]}]}]})
    errors = " | ".join(validate_plan(bad, plan, pack))
    assert "RQ2 n'a pas de section" in errors            # question oubliée
    assert "F5 n'appartient pas" in errors               # facette d'une autre question
    assert "F1 est utilisée dans plusieurs thèmes" in errors
    assert "F2, qui a des preuves, n'est dans aucun thème" in errors


def test_fallback_plan_is_always_valid_in_shape():
    plan, matrix = prepare_plan_matrix_only()
    fallback = fallback_plan(plan, QUESTIONS, ["note"])
    assert fallback.source == "fallback" and {s.rq_id for s in fallback.sections} == {"RQ1", "RQ2"}
    assert sum(len(s.themes) for s in fallback.sections) == 8


def _items():
    mk = lambda i, paper, value, quote, kind="found": EvidenceItem(
        evidence_id=f"E{i}", paper_id=paper, facet_id="F1", rq_id="RQ1", category="design", kind=kind,
        value=value, quote=quote, chunk_id=f"{paper}_p1_c1", page=1)
    return {"E1": mk(1, A, "Sensibilité de 71 %, 0,89 de spécificité", "sensitivity of 71%, specificity 0.89"),
            "E2": mk(2, B, "", "", "not_reported")}


def test_numbers_are_compared_across_formats():
    assert numbers_in("0,82 et 82 % et 1.5") >= {0.82, 82.0, 1.5}
    ok = check_sentences([{"text": "Sensibilité de 71 % et spécificité de 0,89.", "evidence_ids": ["E1"]}], _items(), {A, B})
    assert ok[0].status == "verified"
    ratio = check_sentences([{"text": "La sensibilité est de 0,71.", "evidence_ids": ["E1"]}], _items(), {A, B})
    assert ratio[0].status == "verified"                 # 71 % = 0,71


def test_check_rejects_unsupported_sentences():
    items = _items()
    cases = [
        ({"text": "Un score de 95 % est atteint.", "evidence_ids": ["E1"]}, "nombre absent"),
        ({"text": "Sans preuve.", "evidence_ids": []}, "aucune preuve citée"),
        ({"text": "Preuve inventée.", "evidence_ids": ["E99"]}, "non autorisée"),
        ({"text": f"L'étude {B} a fait mieux.", "evidence_ids": ["E1"]}, "nommée mais non citée"),
    ]
    for raw, expected in cases:
        result = check_sentences([raw], items, {A, B})[0]
        assert result.status == "rejected" and expected in " ".join(result.problems)


def test_paper_ids_and_brackets_do_not_trigger_number_errors():
    sentence = {"text": "L'étude arxiv-2512-11261 [arxiv-2512-11261, p. 3] décrit le jeu de données.", "evidence_ids": ["E1"]}
    items = {"E1": _items()["E1"].model_copy(update={"paper_id": "arxiv-2512-11261"})}
    result = check_sentences([sentence], items, {"arxiv-2512-11261"})[0]
    assert result.status == "verified" and "[" not in result.text


def test_render_citations_deduplicates_and_marks_not_reported():
    items = _items()
    assert render_citations(["E1", "E1", "E2"], items) == f"[{A}, p. 1] [{B}, non rapporté]"


# -- étape complète -----------------------------------------------------------------------------------------------------

def test_stage_writes_verified_text_and_waits_for_g6(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    prepare(store)
    router = Router([good_plan()], ok_writers())
    result = stage(prompts).run(make_ctx(store, router))
    outcome = store.read_artifact("synthesis", SynthesisOutcome)
    assert result.status == "waiting_human" and result.review_items[0].id.startswith("G6:synthesis:")
    assert outcome.plan.source == "llm" and outcome.summary.written == 3 and outcome.summary.sentences_rejected == 0
    assert outcome.cited_papers == [A, B] and router.calls == 4        # 1 plan + 3 thèmes
    draft = (store.run_dir / "report_draft.md").read_text(encoding="utf-8")
    assert "BROUILLON" in draft and f"[{A}, p. 2]" in draft and f"[{B}, non rapporté]" in draft
    assert "## Flux PRISMA" in draft and "## Références (études citées)" in draft and "Titre paper-aaaa" in draft
    assert not (store.run_dir / "report.md").exists()                   # rien d'exporté avant G6


def test_g6_approval_exports_report_from_cache_without_new_calls(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    prepare(store)
    router = Router([good_plan()], ok_writers())
    ctx = make_ctx(store, router)
    first = stage(prompts).run(ctx)
    ctx.queue.close_item(first.review_items[0].id, "approved", "relectrice", "Relu contre les citations.")
    second = stage(prompts).run(ctx)
    assert second.status == "done" and router.calls == 4                # aucun appel de plus
    final = (store.run_dir / "report.md").read_text(encoding="utf-8")
    assert "BROUILLON" not in final and f"[{A}, p. 2]" in final


def test_g6_rejection_blocks_export(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    prepare(store)
    ctx = make_ctx(store, Router([good_plan()], ok_writers()))
    first = stage(prompts).run(ctx)
    ctx.queue.close_item(first.review_items[0].id, "rejected", "relectrice", "Phrase 2 douteuse.")
    second = stage(prompts).run(ctx)
    assert second.status == "failed" and "rejetée" in second.message
    assert not (store.run_dir / "report.md").exists()


def test_fabricated_number_is_repaired_once_and_unrepaired_sentence_is_dropped(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    prepare(store)
    writers = ok_writers()
    writers["Conception et données"] = [
        sentences((f"L'étude {A} évalue 999 articles.", ["E1"])),        # nombre inventé
        sentences((f"L'étude {A} évalue 120 articles.", ["E1"]),
                  ("Un résultat de 55 % est atteint.", ["E2"]))]          # corrigé pour la 1re, toujours faux pour la 2e
    router = Router([good_plan()], writers)
    stage(prompts).run(make_ctx(store, router))
    outcome = store.read_artifact("synthesis", SynthesisOutcome)
    theme = next(t for t in outcome.themes if t.title == "Conception et données")
    assert theme.status == "partial" and router.calls == 5               # plan + 2 essais + 2 thèmes
    assert [s.status for s in theme.sentences] == ["verified", "rejected"]
    draft = (store.run_dir / "report_draft.md").read_text(encoding="utf-8")
    assert "55 %" not in draft and "999" not in draft and "phrase(s) refusée(s)" in draft


def test_theme_without_verified_sentence_is_an_abstention(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    prepare(store)
    writers = ok_writers()
    writers["Modèles et mesures"] = [sentences(("Un score de 77 % est atteint.", ["E3"]))] * 2
    stage(prompts).run(make_ctx(store, Router([good_plan()], writers)))
    outcome = store.read_artifact("synthesis", SynthesisOutcome)
    theme = next(t for t in outcome.themes if t.title == "Modèles et mesures")
    assert theme.status == "abstained" and "contrôle des citations" in theme.note
    draft = (store.run_dir / "report_draft.md").read_text(encoding="utf-8")
    assert "*Abstention" in draft and "Thèmes sans synthèse (abstention)" in draft


def test_invalid_plan_twice_falls_back_to_deterministic_plan(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    prepare(store)
    bad = json.dumps({"sections": [{"rq_id": "RQ1", "themes": [{"title": "Seul thème", "facet_ids": ["F1"]}]}]})
    router = Router([bad, bad], {})
    stage(prompts).run(make_ctx(store, router))
    outcome = store.read_artifact("synthesis", SynthesisOutcome)
    assert outcome.plan.source == "fallback" and any("plan de secours" in n for n in outcome.plan.notes)
    assert len(outcome.themes) == 8 and outcome.summary.written == 8 and outcome.summary.llm_error == 0
    assert router.calls == 2 + 8                                         # 2 essais de plan + 1 appel par thème


def test_reuses_llm_plan_and_unchanged_themes_but_not_after_force(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    prepare(store)
    router = Router([good_plan(), good_plan()], {**ok_writers(), "Modèles et mesures": [
        sentences(("Les modèles sont décrits.", ["E3", "E4"])), sentences(("Les modèles sont décrits.", ["E3", "E4"]))],
        "Conception et données": ok_writers()["Conception et données"] * 2,
        "Résultats et limites": ok_writers()["Résultats et limites"] * 2})
    ctx = make_ctx(store, router)
    stage(prompts).run(ctx)
    assert router.calls == 4
    stage(prompts).run(ctx)
    assert router.calls == 4                                              # plan et thèmes repris du cache
    stage(prompts, force=True).run(ctx)
    assert router.calls == 8                                              # --force refait tout


def test_stage_waits_for_the_open_g5_decision_on_missing_facets_and_makes_no_llm_call(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    prepare(store, missing=True)
    router = Router([], {})
    ctx = make_ctx(store, router)
    ctx.queue.open_item("G5", "facet_matrix", "P1:F1", "Facette bloquante F1 manquante pour P1.")
    result = stage(prompts).run(ctx)
    assert result.status == "waiting_human" and "décision" in result.message and router.calls == 0


def test_stage_is_not_blocked_by_missing_facets_once_decided(tmp_path, prompts):
    """Plus d'impasse : une facette manquante dont la décision G5 est prise reste signalée « manquant » mais ne bloque plus."""
    store = RunStore(tmp_path, "run1")
    prepare(store, missing=True)
    router = Router([good_plan()], ok_writers())
    ctx = make_ctx(store, router)
    result = stage(prompts).run(ctx)
    assert "manquantes" not in result.message and router.calls > 0

def test_invalid_writer_json_is_retried_once(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    prepare(store)
    writers = ok_writers()
    good = writers["Modèles et mesures"][0]
    writers["Modèles et mesures"] = ['{"abstain": false, "sentences": [{"text": "tronqué', good]   # JSON coupé, puis réponse valide
    router = Router([good_plan()], writers)
    stage(prompts).run(make_ctx(store, router))
    outcome = store.read_artifact("synthesis", SynthesisOutcome)
    theme = next(t for t in outcome.themes if t.title == "Modèles et mesures")
    assert theme.status == "written" and outcome.summary.llm_error == 0 and router.calls == 5


def test_theme_that_stays_invalid_is_reported_and_a_partial_draft_is_written(tmp_path, prompts):
    store = RunStore(tmp_path, "run1")
    prepare(store)
    writers = ok_writers()
    writers["Modèles et mesures"] = ["pas du JSON", "toujours pas du JSON"]
    result = stage(prompts).run(make_ctx(store, Router([good_plan()], writers)))
    outcome = store.read_artifact("synthesis", SynthesisOutcome)
    assert result.status == "failed" and "relancez" in result.message
    theme = next(t for t in outcome.themes if t.title == "Modèles et mesures")
    assert theme.status == "llm_error" and "invalide" in theme.note
    draft = (store.run_dir / "report_draft.md").read_text(encoding="utf-8")
    assert "BROUILLON INCOMPLET" in draft and "Thème non rédigé" in draft and f"[{A}, p. 2]" in draft
    assert not (store.run_dir / "report.md").exists()

def test_report_limits_describe_rejected_quality_criteria_accurately(tmp_path, prompts):
    from slrresearch.core.schemas.quality import QualityAssessment, QualityOutcome, QualityPaper, QualitySummary
    store = RunStore(tmp_path, "run1")
    prepare(store)
    mk = lambda cid, rating, status: QualityAssessment(criterion_id=cid, rating=rating, confidence=0.9, status=status)
    ok = QualityPaper(paper_id=A, fingerprint=H, status="complete",
                      assessments=[mk("Q1", "yes", "accepted"), mk("Q2", "partial", "accepted")])
    bad = QualityPaper(paper_id=B, fingerprint=H, status="rejected",
                       assessments=[mk("Q1", "not_reported", "rejected"), mk("Q2", "partial", "rejected")])
    items = ok.assessments + bad.assessments
    ratings = {r: sum(i.rating == r for i in items) for r in ("yes", "partial", "no", "not_reported")}
    store.write_artifact("quality", QualityOutcome, QualityOutcome(
        version="v", rubric_version="r", judge_model="m", plan_hash=H, papers=[ok, bad],
        summary=QualitySummary(papers=2, complete=1, waiting_human=0, incomplete=0, rejected=1, assessments=4, accepted=2,
                               human_review=0, rejected_items=2, llm_errors=0, ratings=ratings, llm_calls=0, tokens=0)))
    stage(prompts).run(make_ctx(store, Router([good_plan()], ok_writers())))
    draft = (store.run_dir / "report_draft.md").read_text(encoding="utf-8")
    assert "Profil qualité utilisable pour 1 études sur 2" in draft
    assert "rejetés en revue G4 : 2" in draft and "pas encore utilisables" not in draft