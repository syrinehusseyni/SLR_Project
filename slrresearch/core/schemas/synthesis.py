"""Schémas de l'étape 9 : flux PRISMA, tableaux, plan, preuves autorisées, phrases vérifiées, artefact `synthesis`.

Pas de `from __future__ import annotations` ici : il casse les `Literal` de Pydantic chargés par importlib.
"""
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class PrismaFlow(BaseModel):
    """Nombres réels du pipeline, jamais saisis à la main. Les écarts entre étapes vont dans `warnings`."""
    identified: int = Field(ge=0)            # notices récupérées, toutes sources confondues
    duplicates_removed: int = Field(ge=0)
    unique: int = Field(ge=0)                # études uniques après déduplication
    screened: int = Field(ge=0)              # titres/résumés examinés
    excluded: int = Field(ge=0)
    included: int = Field(ge=0)
    screening_pending: int = Field(ge=0)     # encore en attente de décision G2
    reports_sought: int = Field(ge=0)        # PDF recherchés (= études incluses)
    reports_obtained: int = Field(ge=0)
    reports_not_obtained: int = Field(ge=0)  # à fournir à la main ou indisponibles
    texts_extracted: int = Field(ge=0)
    extraction_failed: int = Field(ge=0)
    quality_appraised: int = Field(ge=0)     # articles passés dans l'évaluation qualité
    quality_complete: int = Field(ge=0)
    quality_waiting_review: int = Field(ge=0)
    quality_incomplete: int = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)


class StudyTableCell(BaseModel):
    status: str
    value: str = ""
    quote: str = ""
    chunk_id: str = ""
    page: int | None = Field(default=None, ge=1)


class StudyTableRow(BaseModel):
    paper_id: str = Field(min_length=1)
    cells: dict[str, StudyTableCell]         # clé = identifiant de facette source (F1, F2...)


class StudyTable(BaseModel):
    """Tableau des caractéristiques des études : une colonne par facette source du plan."""
    columns: list[str] = Field(min_length=1)
    labels: dict[str, str]
    rows: list[StudyTableRow] = Field(min_length=1)


class QualityProfileCell(BaseModel):
    """Un critère Q1..Q6 d'un article. Jamais additionné : pas de score global."""
    criterion_id: str
    rating: str | None = None                # yes / partial / no / not_reported, seulement si utilisable
    usable: bool                             # vrai seulement si l'évaluation est acceptée
    status: str
    reviewer: str = ""
    chunk_id: str = ""
    page: int | None = Field(default=None, ge=1)


class QualityProfileRow(BaseModel):
    paper_id: str = Field(min_length=1)
    paper_status: str
    cells: list[QualityProfileCell] = Field(min_length=1)


class QualityProfile(BaseModel):
    criteria: list[str] = Field(min_length=1)
    rows: list[QualityProfileRow] = Field(min_length=1)
    unusable: int = Field(ge=0)              # critères en attente de G4, rejetés ou en erreur


# -- Plan, preuves autorisées, phrases vérifiées, artefact `synthesis` --------------------------------------------------

class EvidenceItem(BaseModel):
    """Une preuve que le writer a le droit de citer : une cellule de la matrice (étape 7) déjà vérifiée."""
    evidence_id: str = Field(pattern=r"^E[0-9]+$")
    paper_id: str = Field(min_length=1)
    facet_id: str = Field(pattern=r"^F[0-9]+$")
    rq_id: str = Field(pattern=r"^RQ[0-9]+$")
    category: str = Field(min_length=1)
    label: str = ""
    kind: Literal["found", "not_reported", "contradictory"]
    value: str = ""
    quote: str = ""
    chunk_id: str = ""
    page: int | None = Field(default=None, ge=1)


class PlanTheme(BaseModel):
    title: str = Field(min_length=3)
    facet_ids: list[str] = Field(min_length=1)


class PlanSection(BaseModel):
    rq_id: str = Field(pattern=r"^RQ[0-9]+$")
    question: str = ""
    themes: list[PlanTheme] = Field(min_length=1)


class SynthesisPlan(BaseModel):
    source: Literal["llm", "fallback"]       # fallback = plan déterministe quand le plan du LLM reste invalide
    sections: list[PlanSection] = Field(min_length=1)
    notes: list[str] = Field(default_factory=list)


class Sentence(BaseModel):
    text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    status: Literal["verified", "rejected"]
    problems: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _coherent(self):
        if self.status == "verified" and (not self.evidence_ids or self.problems):
            raise ValueError("une phrase vérifiée cite au moins une preuve et n'a aucun problème")
        if self.status == "rejected" and not self.problems:
            raise ValueError("une phrase rejetée doit dire pourquoi")
        return self


class ThemeResult(BaseModel):
    rq_id: str = Field(pattern=r"^RQ[0-9]+$")
    title: str = Field(min_length=3)
    facet_ids: list[str] = Field(min_length=1)
    status: Literal["written", "partial", "abstained", "llm_error"]
    fingerprint: str = ""
    sentences: list[Sentence] = Field(default_factory=list)
    note: str = ""


class SynthesisSummary(BaseModel):
    themes: int = Field(ge=0)
    written: int = Field(ge=0)
    partial: int = Field(ge=0)
    abstained: int = Field(ge=0)
    llm_error: int = Field(ge=0)
    sentences_verified: int = Field(ge=0)
    sentences_rejected: int = Field(ge=0)
    cited_papers: int = Field(ge=0)
    llm_calls: int = Field(ge=0)
    tokens: int = Field(ge=0)


class SynthesisOutcome(BaseModel):
    version: str = Field(min_length=1)
    planner_model: str = Field(min_length=1)
    writer_model: str = Field(min_length=1)
    plan_fingerprint: str = Field(min_length=64, max_length=64)
    plan: SynthesisPlan
    prisma: PrismaFlow
    evidence: list[EvidenceItem] = Field(min_length=1)
    themes: list[ThemeResult] = Field(min_length=1)
    cited_papers: list[str] = Field(default_factory=list)
    review_item_id: str = ""
    summary: SynthesisSummary

    @model_validator(mode="after")
    def _consistent(self):
        ids = {item.evidence_id: item for item in self.evidence}
        if len(ids) != len(self.evidence):
            raise ValueError("evidence_id en double")
        verified = [s for t in self.themes for s in t.sentences if s.status == "verified"]
        rejected = [s for t in self.themes for s in t.sentences if s.status == "rejected"]
        for sentence in verified:
            unknown = [e for e in sentence.evidence_ids if e not in ids]
            if unknown:
                raise ValueError(f"phrase vérifiée qui cite des preuves inconnues : {unknown}")
        cited = sorted({ids[e].paper_id for s in verified for e in s.evidence_ids})
        if self.cited_papers != cited:
            raise ValueError("cited_papers doit lister exactement les études citées par les phrases vérifiées")
        s = self.summary
        if s.themes != len(self.themes):
            raise ValueError("summary.themes incohérent")
        for status in ("written", "partial", "abstained", "llm_error"):
            if getattr(s, status) != sum(t.status == status for t in self.themes):
                raise ValueError(f"summary.{status} incohérent")
        if s.sentences_verified != len(verified) or s.sentences_rejected != len(rejected) or s.cited_papers != len(cited):
            raise ValueError("compteurs de phrases ou d'études citées incohérents")
        return self