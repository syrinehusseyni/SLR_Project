"""Rapport Markdown de la synthèse : tableaux, texte vérifié, limites, références des seules études citées."""
from slrresearch.core.schemas.synthesis import SynthesisOutcome
from slrresearch.synthesis.citation_check import render_citations
from slrresearch.synthesis.exclusions import removed_by_reviewer
from slrresearch.synthesis.prisma import render_prisma_markdown
from slrresearch.synthesis.tables import (
    build_quality_profile, build_study_table, render_quality_profile_markdown, render_study_table_markdown,
    unusable_breakdown,
)


def format_reference(paper) -> str:
    """Référence courte : Auteurs (année). Titre. Revue. DOI. `paper` = notice de l'artefact search."""
    authors = list(getattr(paper, "authors", []) or [])
    names = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "") if authors else "Auteur inconnu"
    year = getattr(paper, "year", None)
    parts = [f"{names} ({year if year else 's. d.'}). {getattr(paper, 'title', '') or 'Sans titre'}."]
    if getattr(paper, "venue", ""):
        parts.append(f"{paper.venue}.")
    if getattr(paper, "doi", ""):
        parts.append(f"https://doi.org/{paper.doi}")
    elif getattr(paper, "url", ""):
        parts.append(paper.url)
    return " ".join(parts)


def limits_section(outcome: SynthesisOutcome, profile=None) -> list[str]:
    kinds = {kind: sum(item.kind == kind for item in outcome.evidence) for kind in ("found", "not_reported", "contradictory")}
    abstained = [f"{t.rq_id} · {t.title}" for t in outcome.themes if t.status == "abstained"]
    lines = [
        f"- Preuves utilisées : {kinds['found']} trouvées, {kinds['not_reported']} « non rapportées », "
        f"{kinds['contradictory']} contradictoires. « Non rapporté » veut dire absent des extraits retenus, pas absent de l'article.",
        "- Les études diffèrent par leurs jeux de données, leurs métriques et leurs contextes : les résultats sont décrits "
        "séparément, jamais moyennés ni additionnés, et aucune méta-analyse n'est faite.",
        "- Le contrôle automatique vérifie que les preuves citées existent, que les nombres et les études nommées y figurent ; "
        "il ne juge ni le raisonnement ni la vérité des résultats : la relecture humaine G6 reste nécessaire.",
        "- La grille qualité est propre au projet : elle décrit le reporting, elle n'est pas un outil validé de risque de biais.",
    ]
    withdrawn = sum(removed_by_reviewer(s) for t in outcome.themes for s in t.sentences)
    if withdrawn:
        lines.append(f"- {withdrawn} phrase(s) retirée(s) par le relecteur : leur texte et la raison du retrait sont "
                     "conservés dans l'artefact synthesis.")
    if abstained:
        lines.append("- Thèmes sans synthèse (abstention) : " + " ; ".join(abstained) + ".")
    if outcome.plan.source == "fallback":
        lines.append("- Le plan des thèmes est le plan de secours déterministe (un thème par catégorie de facettes).")
    if profile is not None:
        covered = sum(any(cell.usable for cell in row.cells) for row in profile.rows)
        lines.append(f"- Profil qualité utilisable pour {covered} études sur {len(profile.rows)}.")
        if profile.unusable:
            lines.append(f"- {profile.unusable} critères qualité ne sont pas utilisés ({unusable_breakdown(profile)}). "
                         "Un critère rejeté en revue G4 n'est pas utilisé (justification dans le journal des décisions) : "
                         "l'étude correspondante n'a pas de profil qualité sur ce critère.")
    lines.extend(f"- PRISMA : {warning}" for warning in outcome.prisma.warnings)
    return lines


def render_report(outcome: SynthesisOutcome, topic: str, questions: dict[str, str], papers_by_id: dict,
                            matrix=None, plan=None, quality=None, draft: bool = True, banner: str | None = None) -> str:
    items = {item.evidence_id: item for item in outcome.evidence}
    lines = [f"# Synthèse : {topic}" if topic else "# Synthèse", ""]
    if banner:
        lines += [banner, ""]
    elif draft:
        lines += ["> BROUILLON : en attente de la revue humaine G6. Ne pas diffuser avant validation.", ""]
    lines += ["## Flux PRISMA", "", render_prisma_markdown(outcome.prisma), ""]
    if matrix is not None and plan is not None:
        lines += ["## Caractéristiques des études", "", render_study_table_markdown(build_study_table(matrix, plan)), ""]
    lines += ["## Synthèse narrative par question", ""]
    for section in outcome.plan.sections:
        question = questions.get(section.rq_id, section.question)
        lines += [f"### {section.rq_id}. {question}" if question else f"### {section.rq_id}", ""]
        for theme in (t for t in outcome.themes if t.rq_id == section.rq_id):
            lines += [f"#### {theme.title}", ""]
            verified = [s for s in theme.sentences if s.status == "verified"]
            if theme.status == "llm_error":
                lines += [f"*Thème non rédigé (erreur LLM ou budget) : {theme.note[:200]}*", ""]
                continue
            if not verified:
                lines += [f"*Abstention : {theme.note or 'aucune phrase vérifiable.'}*", ""]
                continue
            lines.append(" ".join(f"{s.text} {render_citations(s.evidence_ids, items)}" for s in verified))
            lines.append("")
            if theme.status == "partial":
                withdrawn = sum(removed_by_reviewer(s) for s in theme.sentences)
                rejected = sum(s.status == "rejected" for s in theme.sentences) - withdrawn
                if rejected:
                    lines += [f"*{rejected} phrase(s) refusée(s) par le contrôle des citations ne figurent pas dans ce texte.*", ""]
                if withdrawn:
                    lines += [f"*{withdrawn} phrase(s) retirée(s) par le relecteur ne figurent pas dans ce texte.*", ""]
    profile = build_quality_profile(quality) if quality is not None else None
    lines += ["## Hétérogénéité et limites", ""] + limits_section(outcome, profile) + [""]
    if profile is not None:
        lines += ["## Profil qualité du reporting", "", render_quality_profile_markdown(profile), ""]
    lines += ["## Références (études citées)", ""]
    for paper_id in outcome.cited_papers:
        paper = papers_by_id.get(paper_id)
        lines.append(f"- [{paper_id}] " + (format_reference(paper) if paper is not None else "notice introuvable dans l'artefact search"))
    return "\n".join(lines).rstrip() + "\n"