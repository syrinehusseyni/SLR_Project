"""Ordre fixe des etapes, artefacts lus et produits, portes humaines.

Ce fichier ne contient que des DONNEES (aucun import d'etape) : on peut donc le lire
et le tester sans rien lancer. Le graphe vient du code reel de chaque etape
(artefacts lus par `read_artifact`, portes ouvertes par `open_item`).

Les noms sont ceux de la commande CLI (ex. « facet-evidence »).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    key: str  # nom de la commande CLI
    artifact: str  # artefact principal produit (runs/<id>/artifacts/<nom>.json)
    requires: tuple[str, ...] = ()  # artefacts d'entree
    gates: tuple[str, ...] = ()  # portes humaines que l'etape peut ouvrir
    extra_inputs: tuple[str, ...] = ()  # fichiers du dossier du run modifies a la main
    final_outputs: tuple[str, ...] = ()  # fichiers finaux du dossier du run (ex. report.md)


PIPELINE: tuple[Step, ...] = (
    Step("questions", "questions"),
    Step("protocol", "protocol", requires=("questions",), gates=("G1",)),
    Step("search", "search", requires=("protocol",)),
    Step("screening", "screening", requires=("protocol", "search"), gates=("G2",)),
    Step("download", "documents", requires=("screening", "search"), gates=("G3",)),
    Step("extraction", "extraction", requires=("documents",)),
    Step("studycards", "study_cards", requires=("extraction",)),
    Step("fidelity", "fidelity", requires=("extraction", "study_cards"), gates=("G5",)),
    Step("facet-plan", "facet_plan", requires=("protocol",), gates=("G1",)),
    Step("facet-evidence", "facet_evidence",
         requires=("extraction", "facet_plan", "fidelity", "study_cards"), gates=("G1", "G5")),
    Step("facet-matrix", "facet_matrix", requires=("facet_evidence", "facet_plan"), gates=("G5",)),
    Step("quality", "quality",
         requires=("extraction", "facet_evidence", "facet_matrix", "facet_plan"), gates=("G4",)),
    Step("synthesis", "synthesis",
         requires=("documents", "extraction", "facet_matrix", "facet_plan", "quality", "screening", "search"),
         gates=("G6",), extra_inputs=("synthesis_exclusions.json",), final_outputs=("report.md",)),
)

_ALIASES = {"study-cards": "studycards", "study_cards": "studycards"}


def normalize_key(key: str) -> str:
    """« facet_evidence » et « facet-evidence » designent la meme etape."""
    k = key.strip().lower()
    if k in _ALIASES:
        return _ALIASES[k]
    return k.replace("_", "-")


def find_step(key: str, pipeline: tuple[Step, ...] = PIPELINE) -> Step:
    wanted = normalize_key(key)
    for step in pipeline:
        if step.key == wanted:
            return step
    valid = ", ".join(s.key for s in pipeline)
    raise ValueError(f"etape inconnue : {key!r} (etapes possibles : {valid})")


def select_steps(from_key: str | None = None, until_key: str | None = None, only_key: str | None = None,
                 pipeline: tuple[Step, ...] = PIPELINE) -> list[Step]:
    """Etapes a examiner, dans l'ordre fixe. --only exclut --from et --until."""
    if only_key and (from_key or until_key):
        raise ValueError("--only ne se combine pas avec --from ni --until")
    if only_key:
        return [find_step(only_key, pipeline)]
    keys = [s.key for s in pipeline]
    start = keys.index(find_step(from_key, pipeline).key) if from_key else 0
    end = keys.index(find_step(until_key, pipeline).key) if until_key else len(keys) - 1
    if start > end:
        raise ValueError(f"--from ({from_key}) vient apres --until ({until_key}) dans l'ordre du pipeline")
    return list(pipeline[start:end + 1])


def producer_of(artifact: str, pipeline: tuple[Step, ...] = PIPELINE) -> Step | None:
    return next((s for s in pipeline if s.artifact == artifact), None)