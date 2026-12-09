"""Preuves autorisées pour la synthèse : seulement des cellules de la matrice (étape 7) déjà vérifiées.

Le writer ne reçoit jamais autre chose : pas de texte libre d'article, pas de preuve rejetée ou manquante.
"""
import re

from slrresearch.core.schemas.synthesis import EvidenceItem

_KINDS = {"found": "found", "not_reported": "not_reported", "contradictory": "contradictory"}


def facet_number(facet_id: str) -> int:
    match = re.search(r"\d+", facet_id)
    return int(match.group()) if match else 0


def build_evidence_pack(matrix, plan) -> list[EvidenceItem]:
    """Une preuve par cellule utilisable, identifiants E1, E2... stables (tri par étude puis par facette).

    - `found` n'est gardée que si valeur, citation, chunk et page sont tous présents ;
    - `not_reported` et `contradictory` sont gardées : ce sont des résultats à écrire, pas des trous à cacher ;
    - `missing` n'est jamais citable.
    """
    labels = {source.facet_id: source.original_label for source in plan.source_facets}
    cells = []
    for paper in matrix.papers:
        for cell in paper.cells:
            if cell.facet_id not in labels or cell.status not in _KINDS:
                continue
            if cell.status == "found" and not (cell.value and cell.quote and cell.chunk_id and cell.page):
                continue
            cells.append(cell)
    cells.sort(key=lambda c: (c.paper_id, facet_number(c.facet_id)))
    return [EvidenceItem(evidence_id=f"E{index}", paper_id=cell.paper_id, facet_id=cell.facet_id, rq_id=cell.rq_id,
                         category=cell.category, label=labels[cell.facet_id], kind=_KINDS[cell.status],
                         value=cell.value, quote=cell.quote, chunk_id=cell.chunk_id, page=cell.page)
            for index, cell in enumerate(cells, start=1)]


def facets_by_rq(plan) -> dict[str, list[str]]:
    """RQ -> identifiants de facettes sources, dans l'ordre F1, F2..."""
    result: dict[str, list[str]] = {}
    for source in sorted(plan.source_facets, key=lambda s: facet_number(s.facet_id)):
        result.setdefault(source.rq_id, []).append(source.facet_id)
    return dict(sorted(result.items(), key=lambda kv: facet_number(kv[0])))