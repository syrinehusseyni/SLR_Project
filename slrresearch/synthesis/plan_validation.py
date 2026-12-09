"""Validation d'un plan de synthèse AVANT toute exécution, et plan de secours déterministe.

Le LLM propose des thèmes ; le programme refuse tout plan qui invente une facette, oublie une question
ou laisse de côté une facette qui a des preuves.
"""
from slrresearch.core.schemas.synthesis import EvidenceItem, PlanSection, PlanTheme, SynthesisPlan
from slrresearch.synthesis.evidence_pack import facets_by_rq

MAX_THEMES = 4


def validate_plan(proposal: SynthesisPlan, plan, pack: list[EvidenceItem]) -> list[str]:
    """Liste d'erreurs en français ; vide = plan accepté."""
    errors: list[str] = []
    expected = facets_by_rq(plan)
    got = [section.rq_id for section in proposal.sections]
    if len(got) != len(set(got)):
        errors.append("une question de recherche apparaît dans plusieurs sections")
    for rq_id in expected:
        if rq_id not in got:
            errors.append(f"la question {rq_id} n'a pas de section")
    for rq_id in got:
        if rq_id not in expected:
            errors.append(f"la section {rq_id} ne correspond à aucune question ayant des facettes")
    with_evidence = {(item.rq_id, item.facet_id) for item in pack}
    for section in proposal.sections:
        allowed = expected.get(section.rq_id, [])
        if not 1 <= len(section.themes) <= MAX_THEMES:
            errors.append(f"{section.rq_id} : il faut entre 1 et {MAX_THEMES} thèmes")
        titles = [theme.title.strip().casefold() for theme in section.themes]
        if len(titles) != len(set(titles)):
            errors.append(f"{section.rq_id} : titres de thèmes en double")
        used: list[str] = []
        for theme in section.themes:
            for facet_id in theme.facet_ids:
                if facet_id not in allowed:
                    errors.append(f"{section.rq_id} : la facette {facet_id} n'appartient pas à cette question")
                elif facet_id in used:
                    errors.append(f"{section.rq_id} : la facette {facet_id} est utilisée dans plusieurs thèmes")
                used.append(facet_id)
        for facet_id in allowed:
            if (section.rq_id, facet_id) in with_evidence and facet_id not in used:
                errors.append(f"{section.rq_id} : la facette {facet_id}, qui a des preuves, n'est dans aucun thème")
    return errors


def fallback_plan(plan, questions: dict[str, str], notes: list[str] | None = None) -> SynthesisPlan:
    """Un thème par catégorie de facettes et par question. Toujours valide, jamais créatif."""
    labels = {facet.id: facet.label for facet in plan.facets}
    by_id = {source.facet_id: source for source in plan.source_facets}
    sections = []
    for rq_id, facet_ids in facets_by_rq(plan).items():
        groups: dict[str, list[str]] = {}
        for facet_id in facet_ids:
            groups.setdefault(by_id[facet_id].category, []).append(facet_id)
        themes = [PlanTheme(title=labels.get(category, category), facet_ids=ids) for category, ids in groups.items()]
        sections.append(PlanSection(rq_id=rq_id, question=questions.get(rq_id, ""), themes=themes))
    return SynthesisPlan(source="fallback", sections=sections, notes=list(notes or []))