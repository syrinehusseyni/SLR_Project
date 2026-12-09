"""Flux PRISMA calculé depuis les artefacts du pipeline (aucun LLM, aucun nombre saisi à la main)."""
from slrresearch.core.schemas.synthesis import PrismaFlow


def build_prisma(search, screening, documents, extraction, quality=None) -> PrismaFlow:
    """Prend les 4 ou 5 artefacts déjà validés (objets avec un attribut `.summary`).

    Les contrôles de cohérence ne font pas échouer : un écart est signalé dans `warnings`,
    car c'est une information à écrire dans le rapport, pas à cacher.
    """
    s, sc, d, e = search.summary, screening.summary, documents.summary, extraction.summary
    q = quality.summary if quality is not None else None
    not_obtained = d.manual_required + d.unavailable
    flow = PrismaFlow(
        identified=s.retrieved, duplicates_removed=s.duplicates_removed, unique=s.unique,
        screened=sc.total, excluded=sc.excluded, included=sc.included, screening_pending=sc.pending,
        reports_sought=d.total, reports_obtained=d.downloaded, reports_not_obtained=not_obtained,
        texts_extracted=e.extracted, extraction_failed=e.failed,
        quality_appraised=q.papers if q else 0, quality_complete=q.complete if q else 0,
        quality_waiting_review=q.waiting_human if q else 0,
        quality_incomplete=(q.incomplete + q.rejected) if q else 0,
    )
    warnings = []
    if s.retrieved - s.duplicates_removed != s.unique:
        warnings.append(f"notices ({s.retrieved}) - doublons ({s.duplicates_removed}) != études uniques ({s.unique})")
    if sc.included + sc.excluded + sc.pending != sc.total:
        warnings.append("screening : inclus + exclus + en attente != total examiné")
    if sc.total != s.unique:
        warnings.append(f"screening : {sc.total} études examinées pour {s.unique} études uniques")
    if sc.pending:
        warnings.append(f"{sc.pending} décisions de screening (G2) encore ouvertes : le nombre d'inclus peut changer")
    if d.total != sc.included:
        warnings.append(f"{d.total} rapports recherchés pour {sc.included} études incluses")
    if d.downloaded + not_obtained != d.total:
        warnings.append("téléchargement : obtenus + non obtenus != recherchés")
    if e.total + e.skipped_unavailable != d.total:
        warnings.append(f"extraction : {e.total} papiers traités + {e.skipped_unavailable} sans PDF != {d.total} rapports recherchés")
    if q is not None and q.papers != e.extracted:
        warnings.append(f"qualité : {q.papers} articles évalués pour {e.extracted} textes extraits")
    return flow.model_copy(update={"warnings": warnings})


def render_prisma_markdown(flow: PrismaFlow) -> str:
    lines = [
        "| Phase | Nombre |", "|---|---:|",
        f"| Notices identifiées (toutes sources) | {flow.identified} |",
        f"| Doublons retirés | {flow.duplicates_removed} |",
        f"| Études uniques | {flow.unique} |",
        f"| Études examinées (titre/résumé) | {flow.screened} |",
        f"| Études exclues | {flow.excluded} |",
        f"| Études incluses | {flow.included} |",
        f"| Décisions de screening encore ouvertes | {flow.screening_pending} |",
        f"| Rapports recherchés | {flow.reports_sought} |",
        f"| Rapports obtenus | {flow.reports_obtained} |",
        f"| Rapports non obtenus | {flow.reports_not_obtained} |",
        f"| Textes extraits | {flow.texts_extracted} |",
        f"| Extractions en échec | {flow.extraction_failed} |",
        f"| Articles évalués en qualité | {flow.quality_appraised} |",
        f"| Évaluations terminées | {flow.quality_complete} |",
        f"| En attente de revue G4 | {flow.quality_waiting_review} |",
        f"| Incomplètes ou rejetées | {flow.quality_incomplete} |",
    ]
    if flow.warnings:
        lines += ["", "Écarts à expliquer dans le rapport :"] + [f"- {w}" for w in flow.warnings]
    return "\n".join(lines)