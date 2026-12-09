"""Fermeture d'un point de revue AVEC les contrôles de la porte : un seul endroit, utilisé par le CLI et l'interface.

Pourquoi : un point fermé ne peut plus être rouvert. Une décision hors vocabulaire (faute de frappe) ou un PDF déposé
inutilisable doivent donc être refusés AVANT la fermeture. Ce module ne contient pas de logique d'étape : il réutilise
les constantes et la vérification de PDF des étapes elles-mêmes.

Toutes les erreurs sont des `ReviewError` (sous-classe de SLRError) : le CLI les affiche déjà en « ERREUR : ... ».
"""
from slrresearch.core.errors import ReviewError
from slrresearch.core.schemas.search import SearchOutcome
from slrresearch.download.agent import DownloadSettings
from slrresearch.download.stage import G3_DECISIONS, manual_pdf_problem
from slrresearch.hitl.queue import ReviewItem, ReviewQueue
from slrresearch.screening.stage import HUMAN_DECISIONS

APPROVAL = ("approved", "rejected")

# Vocabulaire de décision de chaque porte (le premier mot est la proposition par défaut dans l'interface).
DECISIONS: dict[str, tuple[str, ...]] = {
    "G1": APPROVAL,
    "G2": tuple(HUMAN_DECISIONS),
    "G3": tuple(G3_DECISIONS),
    "G4": APPROVAL,
    "G5": APPROVAL,
    "G6": APPROVAL,
}


def gate_of(item_id: str) -> str:
    return item_id.split(":", 1)[0]


def allowed_decisions(gate: str) -> tuple[str, ...]:
    return DECISIONS.get(gate, ())


def _quoted(words: tuple[str, ...]) -> str:
    return " ou ".join(f"« {w} »" for w in words)


def validate_decision(store, item_id: str, decision: str) -> str:
    """Renvoie la décision nettoyée, ou lève ReviewError (rien n'est fermé, le point reste ouvert)."""
    gate = gate_of(item_id)
    words = DECISIONS.get(gate)
    if words is None:
        return decision  # porte inconnue : close_item refusera si le point n'existe pas
    cleaned = decision.strip().lower()
    if cleaned not in words:
        raise ReviewError(f"pour la porte {gate}, la décision doit être {_quoted(words)} (reçu : {decision!r}).")
    if gate == "G3" and cleaned == "provided":
        paper_id = item_id.split(":", 2)[2]
        paper = next((p for p in store.read_artifact("search", SearchOutcome).papers if p.id == paper_id), None)
        if paper is None:
            raise ReviewError(f"papier inconnu dans l'artefact search : {paper_id}")
        problem = manual_pdf_problem(store, paper, DownloadSettings())
        if problem:
            raise ReviewError(f"le PDF déposé est inutilisable : {problem}")
    return cleaned


def close_review_item(store, queue: ReviewQueue, item_id: str, decision: str, decided_by: str, justification: str) -> ReviewItem:
    """Valide la décision (vocabulaire de la porte, PDF pour G3), puis ferme le point avec justification obligatoire."""
    return queue.close_item(item_id, validate_decision(store, item_id, decision), decided_by, justification)