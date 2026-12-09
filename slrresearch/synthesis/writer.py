"""Writer de l'étape 9 : un appel par thème, avec les seules preuves autorisées de ce thème."""
import json

from slrresearch.core.schemas.synthesis import EvidenceItem

PROMPT_NAME = "synthesis_writer.txt"


def writer_context(question: str, title: str, items: list[EvidenceItem], rejected: list[dict] | None = None) -> dict:
    context = {
        "research_question": question,
        "theme": title,
        "evidence": [{"evidence_id": item.evidence_id, "paper_id": item.paper_id, "facet": item.label,
                      "kind": item.kind, "value": item.value, "quote": item.quote, "page": item.page}
                     for item in items],
    }
    if rejected:
        context["rejected_sentences"] = rejected
    return context


def build_prompt(template: str, context: dict) -> str:
    return template.replace("{{context}}", json.dumps(context, ensure_ascii=False, indent=2))


def parse_writer(text: str) -> tuple[list[dict], bool, str]:
    """(phrases brutes, abstention, raison). Lève ValueError si la forme n'est pas respectée."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("aucun objet JSON dans la réponse du writer")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("la réponse du writer doit être un objet JSON")
    sentences = data.get("sentences", [])
    if not isinstance(sentences, list) or any(not isinstance(s, dict) or not isinstance(s.get("text", ""), str)
                                              or not isinstance(s.get("evidence_ids", []), list) for s in sentences):
        raise ValueError("« sentences » doit être une liste de {text, evidence_ids}")
    abstain = bool(data.get("abstain"))
    if not abstain and not sentences:
        raise ValueError("le writer n'a ni écrit de phrase ni déclaré d'abstention")
    return sentences, abstain, str(data.get("reason", ""))