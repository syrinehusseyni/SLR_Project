"""File de revue pour l'interface : contexte lisible d'un point, dépôt d'un PDF pour G3. Fermeture = hitl.validation."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from slrresearch.core.errors import SLRError
from slrresearch.core.schemas.documents import DocumentsOutcome
from slrresearch.core.schemas.facet_plan import FacetPlanOutcome
from slrresearch.core.schemas.protocol_plan import Protocol
from slrresearch.core.schemas.screening import ScreeningOutcome
from slrresearch.core.schemas.search import SearchOutcome
from slrresearch.download.agent import DownloadSettings
from slrresearch.download.stage import manual_pdf_path, manual_pdf_problem
from slrresearch.hitl.queue import ReviewItem


@dataclass
class ItemContext:
    title: str
    lines: list[tuple[str, str]] = field(default_factory=list)  # (libellé, texte)
    paper_id: str = ""
    pdf_target: str = ""   # G3 : emplacement attendu du PDF déposé


def _find_paper(store, paper_id: str):
    try:
        return next((p for p in store.read_artifact("search", SearchOutcome).papers if p.id == paper_id), None)
    except SLRError:
        return None


def _paper_lines(paper) -> list[tuple[str, str]]:
    lines = [("Titre", paper.title)]
    if paper.year:
        lines.append(("Année", str(paper.year)))
    if paper.authors:
        lines.append(("Auteurs", ", ".join(paper.authors[:6]) + (" et al." if len(paper.authors) > 6 else "")))
    if paper.doi:
        lines.append(("DOI", f"https://doi.org/{paper.doi}"))
    elif paper.url:
        lines.append(("Lien", paper.url))
    lines.append(("Résumé", paper.abstract or "(aucun résumé disponible)"))
    return lines


def item_context(store, item: ReviewItem) -> ItemContext:
    """Ce qu'un relecteur doit voir pour décider. Tout vient des artefacts ; en cas de lecture impossible, la raison seule."""
    ctx = ItemContext(title=item.id, lines=[("Pourquoi une revue", item.reason)])
    try:
        if item.gate in ("G2", "G3") and item.target_type == "paper":
            ctx.paper_id = item.target_id
            paper = _find_paper(store, item.target_id)
            if paper is not None:
                ctx.title = paper.title
                ctx.lines += _paper_lines(paper)
            if item.gate == "G2":
                record = next((r for r in store.read_artifact("screening", ScreeningOutcome).records
                               if r.paper_id == item.target_id), None)
                if record is not None:
                    ctx.lines.append(("Règles (agent A)", f"{record.rule.decision} : " + " ; ".join(record.rule.reasons)))
                    if record.llm is not None:
                        ctx.lines.append(("LLM (agent B)", f"{record.llm.decision} (confiance {record.llm.confidence:.2f}) : "
                                          + " ; ".join(record.llm.reasons)))
                    elif record.llm_status != "not_run":
                        ctx.lines.append(("LLM (agent B)", f"pas de verdict ({record.llm_status})"))
                    if record.escalation:
                        ctx.lines.append(("Motif d'escalade", record.escalation))
            else:
                ctx.pdf_target = str(manual_pdf_path(store, item.target_id))
                record = next((r for r in store.read_artifact("documents", DocumentsOutcome).records
                               if r.paper_id == item.target_id), None)
                if record is not None and record.attempts:
                    ctx.lines.append(("Tentatives automatiques", "\n".join(
                        f"{a.resolver} : {a.validation} (HTTP {a.http_status or '-'})" for a in record.attempts)))
        elif item.gate == "G1" and item.target_type == "protocol":
            protocol = store.read_artifact("protocol", Protocol)
            ctx.title = f"Protocole : {protocol.topic}"
            ctx.lines.append(("Questions", "\n".join(f"{q.identifier}. {q.question}" for q in protocol.questions)))
            crit = protocol.criteria
            ctx.lines.append(("Critères d'inclusion", "\n".join(f"{c.id} : {c.text}" for c in crit.inclusion)))
            ctx.lines.append(("Critères d'exclusion", "\n".join(f"{c.id} : {c.text}" for c in crit.exclusion)))
            ctx.lines.append(("Facettes", "\n".join(
                f"{f.id} ({f.rq_id}{', bloquante' if f.blocking else ''}) : {f.label} : {f.description}" for f in protocol.facets)))
        elif item.gate == "G1" and item.target_type == "facet_plan":
            plan = store.read_artifact("facet_plan", FacetPlanOutcome)
            ctx.title = f"Plan des facettes : {len(plan.source_facets)} facettes source, {len(plan.facets)} cibles d'extraction"
            for facet in plan.facets:
                sources = [s for s in plan.source_facets if s.facet_id in facet.source_facet_ids]
                ctx.lines.append((f"{facet.label} ({facet.id}{', bloquante' if facet.blocking else ''})", "\n".join(
                    [f"Questions : {', '.join(facet.rq_ids)}", f"Requête anglaise : {facet.query_en}", "Facettes rangées ici :"]
                    + [f"  {s.facet_id} ({s.rq_id}) : {s.original_label} : {s.original_description}" for s in sources])))
    except SLRError:
        pass  # artefact absent ou illisible : on garde au moins la raison
    return ctx


def deposit_pdf(store, paper_id: str, data: bytes) -> str:
    """Enregistre le PDF déposé pour G3. Renvoie '' s'il est utilisable, sinon la raison (l'ancien fichier est conservé)."""
    paper = _find_paper(store, paper_id)
    if paper is None:
        return f"papier inconnu dans l'artefact search : {paper_id}"
    target = manual_pdf_path(store, paper_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    previous = target.read_bytes() if target.is_file() else None
    tmp = target.with_suffix(".pdf.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    problem = manual_pdf_problem(store, paper, DownloadSettings())
    if problem:
        if previous is None:
            target.unlink(missing_ok=True)
        else:
            target.write_bytes(previous)
    return problem


@dataclass
class BulkResult:
    closed: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)   # (id du point, raison du refus)


def close_selected_items(store, queue, gate: str, item_ids: list[str], decision: str, decided_by: str,
                         justification: str) -> BulkResult:
    """Ferme les points CHOISIS d'une porte avec la même décision (sélection multiple).

    Chaque point passe par `close_review_item` : mêmes contrôles qu'un point seul (vocabulaire, PDF de G3). Un refus
    n'arrête pas les autres : il est rapporté dans `failed` et le point reste ouvert. Un identifiant qui n'est pas un
    point ouvert de cette porte est refusé (jamais fermé par erreur). La justification est complétée par la mention
    « décision groupée » pour que le journal ne la confonde pas avec une relecture point par point.
    """
    from slrresearch.core.errors import ReviewError
    from slrresearch.hitl.validation import close_review_item
    if not decided_by.strip():
        raise ReviewError("le nom du relecteur est obligatoire.")
    if not justification.strip():
        raise ReviewError("la justification est obligatoire.")
    if not item_ids:
        raise ReviewError("aucun point sélectionné.")
    open_ids = {i.id for i in queue.open_items(gate)}
    note = f"{justification.strip()} [décision groupée : {len(item_ids)} points {gate}]"
    result = BulkResult()
    for item_id in item_ids:
        if item_id not in open_ids:
            result.failed.append((item_id, f"n'est pas un point ouvert de la porte {gate}"))
            continue
        try:
            close_review_item(store, queue, item_id, decision, decided_by, note)
        except SLRError as exc:
            result.failed.append((item_id, str(exc)))
        else:
            result.closed.append(item_id)
    return result


def close_gate_items(store, queue, gate: str, decision: str, decided_by: str, justification: str) -> BulkResult:
    """Ferme TOUS les points ouverts d'une porte avec la même décision (même contrôles que la sélection multiple)."""
    from slrresearch.core.errors import ReviewError
    items = queue.open_items(gate)
    if not items:
        raise ReviewError(f"aucun point ouvert pour la porte {gate}.")
    return close_selected_items(store, queue, gate, [i.id for i in items], decision, decided_by, justification)


def resume_after_close(launcher, store, queue) -> str:
    """« Fermer et reprendre » : relance le pipeline s'il ne reste AUCUN point ouvert ; sinon explique pourquoi pas.

    Renvoie une phrase à afficher. Ne contourne rien : le Runner reprend et s'arrête de lui-même aux portes suivantes.
    """
    from slrresearch.ui.launcher import LaunchRefused
    remaining = queue.list_items(status="open")
    if remaining:
        return f"Le pipeline n'est pas relancé : il reste {len(remaining)} point(s) ouvert(s)."
    try:
        launcher.start(store.run_id)
    except LaunchRefused as exc:
        return f"Le pipeline n'a pas été relancé : {exc}."
    except SLRError as exc:
        return f"Le pipeline n'a pas pu être relancé : {exc}"
    return "Le pipeline a été relancé : suivez-le dans la page « Lancer »."