"""Lecture de la file de revue (hitl.jsonl) pour l'orchestrateur. Lecture seule."""
from slrresearch.hitl.queue import ReviewItem, ReviewQueue

GATES = ("G1", "G2", "G3", "G4", "G5", "G6")


def open_items_for(queue: ReviewQueue, gates: tuple[str, ...]) -> list[ReviewItem]:
    """Points ouverts des portes donnees (dans l'ordre G1..G6)."""
    items: list[ReviewItem] = []
    for gate in GATES:
        if gate in gates:
            items.extend(queue.open_items(gate))
    return items


def unexpected_open_items(queue: ReviewQueue, gates: tuple[str, ...], expected_ids: set[str]) -> list[ReviewItem]:
    """Points ouverts de ces portes que l'etape n'a PAS demandes a ce passage.

    Ex. : un ancien G6 reste ouvert apres un changement de texte. Ils ne bloquent pas le run,
    mais on les signale pour que l'humain les ferme ou les ignore en connaissance de cause.
    """
    return [i for i in open_items_for(queue, gates) if i.id not in expected_ids]


def format_item(item: ReviewItem) -> str:
    return f"{item.id} : {item.reason}"