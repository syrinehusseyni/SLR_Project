"""Planner de l'étape 9 : le LLM propose des thèmes, le programme valide (et corrige une fois, puis plan de secours)."""
import json

from pydantic import ValidationError

from slrresearch.core.errors import LLMError
from slrresearch.core.schemas.synthesis import EvidenceItem, SynthesisPlan
from slrresearch.synthesis.evidence_pack import facets_by_rq
from slrresearch.synthesis.plan_validation import fallback_plan, validate_plan

PROMPT_NAME = "synthesis_planner.txt"
MAX_ATTEMPTS = 2  # un plan, puis un seul replanning avec la liste des erreurs


def planner_context(plan, questions: dict[str, str], pack: list[EvidenceItem]) -> dict:
    expected = facets_by_rq(plan)
    by_id = {source.facet_id: source for source in plan.source_facets}
    counts: dict[str, int] = {}
    for item in pack:
        counts[item.facet_id] = counts.get(item.facet_id, 0) + 1
    return {
        "questions_to_plan": list(expected),
        "questions": {rq_id: questions.get(rq_id, "") for rq_id in expected},
        "facets": [{"facet_id": fid, "rq_id": rq_id, "label": by_id[fid].original_label,
                    "category": by_id[fid].category, "evidence_items": counts.get(fid, 0)}
                   for rq_id, ids in expected.items() for fid in ids],
    }


def parse_plan(text: str, questions: dict[str, str]) -> SynthesisPlan:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("aucun objet JSON dans la réponse du planner")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict) or not isinstance(data.get("sections"), list):
        raise ValueError("la réponse du planner doit contenir une liste « sections »")
    for section in data["sections"]:
        if isinstance(section, dict):
            section["question"] = questions.get(section.get("rq_id"), "")
    return SynthesisPlan.model_validate({"source": "llm", "sections": data["sections"], "notes": []})


def make_plan(client, template: str, plan, questions: dict[str, str], pack: list[EvidenceItem],
              sleep=None, pause: float = 0.0) -> SynthesisPlan:
    """Plan LLM validé ; sinon plan de secours. BudgetExceeded n'est pas rattrapé : le budget décide, pas le planner."""
    context = planner_context(plan, questions, pack)
    errors: list[str] = []
    notes: list[str] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        payload = dict(context)
        if errors:
            payload["previous_errors"] = errors
        if attempt > 1 and pause and sleep:
            sleep(pause)
        try:
            text = client.call(template.replace("{{context}}", json.dumps(payload, ensure_ascii=False, indent=2))).text
            proposal = parse_plan(text, questions)
        except (LLMError, ValueError, ValidationError) as exc:
            errors = [f"réponse inutilisable : {exc}"]
            notes.append(f"essai {attempt} : {errors[0]}")
            continue
        errors = validate_plan(proposal, plan, pack)
        if not errors:
            return proposal.model_copy(update={"notes": notes})
        notes.extend(f"essai {attempt} : {error}" for error in errors)
    notes.append("plan de secours déterministe utilisé : un thème par catégorie de facettes")
    return fallback_plan(plan, questions, notes)