"""Tableaux de l'étape 9 construits depuis les artefacts validés (aucun LLM).

- tableau des caractéristiques des études (matrice étude x facette de l'étape 7) ;
- profil qualité par article (étape 8), sans score global : les critères ne s'additionnent pas.
"""
import re

from slrresearch.core.schemas.synthesis import (
    QualityProfile, QualityProfileCell, QualityProfileRow, StudyTable, StudyTableCell, StudyTableRow,
)


def _facet_number(facet_id: str) -> int:
    match = re.search(r"\d+", facet_id)
    return int(match.group()) if match else 0


def build_study_table(matrix, plan) -> StudyTable:
    """Une colonne par facette source du plan ; une ligne par étude. Cellule absente = pas de cellule dans la matrice."""
    sources = sorted(plan.source_facets, key=lambda source: _facet_number(source.facet_id))
    columns = [source.facet_id for source in sources]
    labels = {source.facet_id: source.original_label for source in sources}
    rows = []
    for paper in matrix.papers:
        cells = {cell.facet_id: StudyTableCell(status=cell.status, value=cell.value, quote=cell.quote,
                                               chunk_id=cell.chunk_id, page=cell.page)
                 for cell in paper.cells if cell.facet_id in labels}
        rows.append(StudyTableRow(paper_id=paper.paper_id, cells=cells))
    return StudyTable(columns=columns, labels=labels, rows=rows)


def _escape(text: str) -> str:
    return re.sub(r"\s+", " ", text).replace("|", "\\|").strip()


def _shorten(text: str, limit: int) -> str:
    text = _escape(text)
    return text if len(text) <= limit else text[: max(limit - 1, 1)].rstrip() + "…"


_STATUS_TEXT = {"not_reported": "non rapporté", "missing": "manquant", "contradictory": "contradictoire"}


def render_study_table_markdown(table: StudyTable, max_value_chars: int = 110) -> str:
    header = ["Étude"] + [_escape(f"{col} · {table.labels[col]}") for col in table.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in table.rows:
        out = [_escape(row.paper_id)]
        for col in table.columns:
            cell = row.cells.get(col)
            if cell is None:
                out.append("—")
            elif cell.status == "found":
                page = f" [p. {cell.page}]" if cell.page else ""
                out.append(_shorten(cell.value, max_value_chars) + page if cell.value else "—")
            else:
                out.append(_STATUS_TEXT.get(cell.status, cell.status))
        lines.append("| " + " | ".join(out) + " |")
    return "\n".join(lines)


def build_quality_profile(quality) -> QualityProfile:
    """Un critère n'est `usable` que s'il est accepté : en attente G4, rejeté ou en erreur, il n'a pas de note."""
    rows, unusable, criteria = [], 0, []
    for paper in quality.papers:
        cells = []
        for item in paper.assessments:
            usable = item.status == "accepted" and item.rating is not None
            unusable += not usable
            if item.criterion_id not in criteria:
                criteria.append(item.criterion_id)
            cells.append(QualityProfileCell(criterion_id=item.criterion_id, rating=item.rating if usable else None,
                                            usable=usable, status=item.status, reviewer=item.reviewer,
                                            chunk_id=item.chunk_id, page=item.page))
        rows.append(QualityProfileRow(paper_id=paper.paper_id, paper_status=paper.status, cells=cells))
    return QualityProfile(criteria=criteria, rows=rows, unusable=unusable)


_RATING_TEXT = {"yes": "oui", "partial": "partiel", "no": "non", "not_reported": "non rapporté"}
_PENDING_TEXT = {"human_review": "à valider (G4)", "rejected": "rejeté (G4)", "llm_error": "erreur"}

_UNUSABLE_LABEL = (("human_review", "en attente de revue G4"), ("rejected", "rejetés en revue G4"), ("llm_error", "en erreur"))


def unusable_breakdown(profile: QualityProfile) -> str:
    """« en attente de revue G4 : 2 ; rejetés en revue G4 : 29 » : pourquoi des critères n'ont pas de note utilisable."""
    counts: dict[str, int] = {}
    for row in profile.rows:
        for cell in row.cells:
            if not cell.usable:
                counts[cell.status] = counts.get(cell.status, 0) + 1
    parts = [f"{label} : {counts[status]}" for status, label in _UNUSABLE_LABEL if counts.get(status)]
    other = sum(n for status, n in counts.items() if status not in dict(_UNUSABLE_LABEL))
    if other:
        parts.append(f"autres : {other}")
    return " ; ".join(parts)


def render_quality_profile_markdown(profile: QualityProfile) -> str:
    header = ["Étude", "Statut"] + profile.criteria
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in profile.rows:
        by_id = {cell.criterion_id: cell for cell in row.cells}
        out = [_escape(row.paper_id), row.paper_status]
        for criterion in profile.criteria:
            cell = by_id.get(criterion)
            if cell is None:
                out.append("—")
            elif cell.usable:
                out.append(_RATING_TEXT.get(cell.rating or "", cell.rating or "—"))
            else:
                out.append(_PENDING_TEXT.get(cell.status, cell.status))
        lines.append("| " + " | ".join(out) + " |")
    lines.append("")
    lines.append("Les notes ne sont pas additionnées : la grille décrit le reporting, elle ne classe pas les études.")
    if profile.unusable:
        lines.append(f"{profile.unusable} critères ne sont pas utilisables ({unusable_breakdown(profile)}).")
    return "\n".join(lines)