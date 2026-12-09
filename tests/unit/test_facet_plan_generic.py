"""Plan des facettes générique : le LLM range, le programme vérifie, l'humain valide en G1. Faux LLM, aucun réseau."""
import pytest

from slrresearch.core.config import Settings
from slrresearch.core.contract import RunContext
from slrresearch.core.errors import BudgetExceeded
from slrresearch.core.schemas.facet_plan import FacetPlanOutcome
from slrresearch.core.schemas.protocol_plan import (Criteria, Criterion, FacetSpec, Protocol, ResearchQuestion, SearchConcept,
                                                    SearchPlan, SourceQuery)
from slrresearch.core.store import RunStore
from slrresearch.evidence.facet_plan import (CATEGORIES, FacetPlanStage, build_facet_plan, build_generic_plan,
                                             parse_mapping)
from slrresearch.ui.overview import open_queue
from slrresearch.ui.review import item_context
from slrresearch.core.trace import Trace


def make_protocol(n=11, blocking_ids=("F1", "F2")):
    questions = [ResearchQuestion(identifier=f"RQ{i}", question=f"Research question number {i} asks something useful?") for i in range(1, 4)]
    facets = [FacetSpec(id=f"F{i}", rq_id=f"RQ{(i - 1) % 3 + 1}", label=f"Label {i}",
                        description=f"Description of facet number {i}", blocking=f"F{i}" in blocking_ids) for i in range(1, n + 1)]
    return Protocol(
        topic="LLM unit test generation", questions=questions,
        concepts=[SearchConcept(id="C1", label="First concept", terms=["large language model", "LLM", "génération"]),
                  SearchConcept(id="C2", label="Second concept", terms=["unit test generation", "test synthesis"])],
        criteria=Criteria(inclusion=[Criterion(id="I1", kind="include", text="Include qualifying studies.")],
                          exclusion=[Criterion(id="E1", kind="exclude", text="Exclude unrelated studies.")]),
        facets=facets, search_plan=SearchPlan(queries=[SourceQuery(source="openalex", query_param="search", query="LLM tests")]))


CYCLE = ["design", "data", "models", "results", "risks_limits", "metrics"]


def good_answer(protocol):
    return "\n".join(f"{f.id} | {CYCLE[i % len(CYCLE)]}" for i, f in enumerate(protocol.facets))


class FakeLLM:
    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def call(self, prompt):
        self.prompts.append(prompt)
        return type("R", (), {"text": self.answers.pop(0)})()


class FakeBudgetLLM:
    def call(self, prompt):
        raise BudgetExceeded("budget d'appels epuise (40/40)")


def ctx_for(tmp_path, llm):
    store = RunStore(tmp_path, "r1")
    return RunContext(store=store, trace=Trace(store.trace_path), queue=open_queue(store), settings=Settings(),
                      llm_factory=lambda role: llm), store


# ---------------------------------------------------------------- analyse du rangement
def test_parse_mapping_accepts_a_complete_mapping_and_tolerates_markdown():
    ids = ["F1", "F2"]
    assert parse_mapping("- F1 | Design\n**F2** | risks_limits.", ids) == [("F1", "design"), ("F2", "risks_limits")]


@pytest.mark.parametrize("text, fragment", [
    ("", "vide"),
    ("F1 | design", "non rangées : F2"),
    ("F1 | design\nF1 | data\nF2 | data", "deux fois"),
    ("F1 | design\nF9 | data", "facette inconnue"),
    ("F1 | design\nF2 | astrologie", "catégorie inconnue"),
    ("F1 design", "non conforme"),
])
def test_parse_mapping_rejects_bad_answers(text, fragment):
    with pytest.raises(ValueError, match=fragment):
        parse_mapping(text, ["F1", "F2"])


# ---------------------------------------------------------------- plan calculé par le programme
def test_generic_plan_with_11_facets_is_valid_and_computed_by_the_program():
    protocol = make_protocol(11)
    plan = build_generic_plan(protocol, dict(parse_mapping(good_answer(protocol), [f.id for f in protocol.facets])))
    assert len(plan.source_facets) == 11 and 1 <= len(plan.facets) <= 8
    assert {s for f in plan.facets for s in f.source_facet_ids} == {f"F{i}" for i in range(1, 12)}
    by_id = {f.id: f for f in plan.facets}
    assert by_id["design"].blocking and not by_id["models"].blocking        # bloquante = au moins une facette bloquante
    assert by_id["design"].rq_ids and all(r in ("RQ1", "RQ2", "RQ3") for r in by_id["design"].rq_ids)
    assert all(f.query_en.isascii() and "large language model" in f.query_en for f in plan.facets)
    assert not any("génération" in f.query_en for f in plan.facets)        # seuls les termes ASCII du sujet
    assert not any("screening" in f.description.lower() or "screening" in f.query_en.lower() for f in plan.facets)
    assert plan.gate_id.startswith("G1:facet_plan:")


def test_generic_plan_skips_empty_categories_and_checks_the_mapping():
    protocol = make_protocol(3)
    plan = build_generic_plan(protocol, {"F1": "data", "F2": "data", "F3": "results"})
    assert [f.id for f in plan.facets] == ["data", "results"]
    with pytest.raises(ValueError, match="incomplet"):
        build_generic_plan(protocol, {"F1": "data"})
    with pytest.raises(ValueError, match="inconnue"):
        build_generic_plan(protocol, {"F1": "data", "F2": "data", "F3": "x"})
    assert set(CATEGORIES) == {"design", "metrics", "models", "data", "parameters", "results", "risks_limits", "methodology"}


def test_demo_legacy_plan_is_untouched_for_the_18_facets():
    protocol = make_protocol(18)
    assert len(build_facet_plan(protocol).facets) == 8
    with pytest.raises(ValueError, match="manquantes"):
        build_facet_plan(make_protocol(11))   # l'ancienne table fixe refuse toujours 11 facettes (c'était l'erreur d'origine)


# ---------------------------------------------------------------- l'étape
def test_stage_proposes_validates_and_opens_g1(tmp_path):
    protocol = make_protocol(11)
    llm = FakeLLM([good_answer(protocol)])
    ctx, store = ctx_for(tmp_path, llm)
    store.write_artifact("protocol", Protocol, protocol.model_dump())
    result = FacetPlanStage().run(ctx)
    assert result.status == "waiting_human" and len(llm.prompts) == 1
    plan = store.read_artifact("facet_plan", FacetPlanOutcome)
    assert len(plan.source_facets) == 11
    assert "11 facettes source" in result.review_items[0].reason and "artifacts/" not in result.review_items[0].reason
    # le relecteur voit le plan dans l'interface (pas de fichier local à ouvrir)
    ctx_item = item_context(store, result.review_items[0])
    assert "Plan des facettes" in ctx_item.title and any("F1" in text for _, text in ctx_item.lines)


def test_stage_repairs_once_then_fails_clearly(tmp_path):
    protocol = make_protocol(11)
    ctx, store = ctx_for(tmp_path, FakeLLM(["n'importe quoi", good_answer(protocol)]))
    store.write_artifact("protocol", Protocol, protocol.model_dump())
    assert FacetPlanStage().run(ctx).status == "waiting_human"
    ctx, store = ctx_for(tmp_path / "b", FakeLLM(["n'importe quoi", "encore faux"]))
    store.write_artifact("protocol", Protocol, protocol.model_dump())
    result = FacetPlanStage().run(ctx)
    assert result.status == "failed" and "reste invalide après un repair" in result.message
    assert not store.exists("facet_plan")                   # rien d'écrit : pas de plan non vérifié


def test_stage_budget_error_is_a_stage_failure_not_a_crash(tmp_path):
    ctx, store = ctx_for(tmp_path, FakeBudgetLLM())
    store.write_artifact("protocol", Protocol, make_protocol(11).model_dump())
    result = FacetPlanStage().run(ctx)
    assert result.status == "failed" and "appel LLM impossible" in result.message


def test_stage_never_changes_the_plan_after_it_was_submitted_for_validation(tmp_path):
    protocol = make_protocol(11)
    llm = FakeLLM([good_answer(protocol)])
    ctx, store = ctx_for(tmp_path, llm)
    store.write_artifact("protocol", Protocol, protocol.model_dump())
    first = FacetPlanStage().run(ctx)
    plan_before = store.read_artifact("facet_plan", FacetPlanOutcome)
    ctx.queue.close_item(first.review_items[0].id, "approved", "rahma", "ok")
    again = FacetPlanStage().run(ctx)                      # reprise : aucun nouvel appel LLM, même plan
    assert len(llm.prompts) == 1 and store.read_artifact("facet_plan", FacetPlanOutcome) == plan_before
    assert again.status == "done"


def test_stage_regenerates_when_the_protocol_facets_change(tmp_path):
    protocol = make_protocol(11)
    ctx, store = ctx_for(tmp_path, FakeLLM([good_answer(protocol), good_answer(make_protocol(11, blocking_ids=("F3",)))]))
    store.write_artifact("protocol", Protocol, protocol.model_dump())
    FacetPlanStage().run(ctx)
    store.write_artifact("protocol", Protocol, make_protocol(11, blocking_ids=("F3",)).model_dump())
    FacetPlanStage().run(ctx)
    assert len(ctx.llm("planner").prompts) == 2