"""Correction du protocole par le relecteur, DEPUIS l'interface, tant que la porte G1 est ouverte.

Remplace l'édition à la main de runs/<run>/artifacts/protocol.json (impossible dans un conteneur Docker).
Ce qui est modifiable : facettes (libellé, description, bloquante), critères (texte), concepts de recherche (libellé,
termes). Les questions ne changent pas (elles sont dans l'artefact « questions » : pour les changer, créez un nouveau run).
Les requêtes de recherche sont reconstruites par l'étape protocole à l'approbation de G1.

Garde-fous : le résultat est revalidé par le schéma `Protocol` AVANT d'être écrit (sinon rien ne change) ; l'ancienne
version est gardée en .bak par le store ; chaque modification est tracée (qui, pourquoi, quoi).
"""
from slrresearch.core.errors import ReviewError
from slrresearch.core.schemas.protocol_plan import Protocol
from slrresearch.core.trace import Trace
from pydantic import ValidationError

GATE_ITEM = "G1:protocol:main"


def read_protocol(store) -> Protocol:
    return store.read_artifact("protocol", Protocol)


def apply_protocol_edits(store, queue, by: str, why: str, facets: dict | None = None, criteria: dict | None = None,
                         concepts: dict | None = None) -> list[str]:
    """facets : {F1: {label, description, blocking}} ; criteria : {I1: texte} ; concepts : {C1: {label, terms: [..]}}.
    Seuls les champs fournis sont changés. Renvoie la liste lisible des changements, ou lève ReviewError."""
    if not by.strip():
        raise ReviewError("le nom du relecteur est obligatoire (il est enregistré avec la modification).")
    if not why.strip():
        raise ReviewError("la justification de la modification est obligatoire.")
    item = queue.get(GATE_ITEM)
    if item is None or item.status != "open":
        raise ReviewError("le protocole ne peut être modifié que tant que la porte G1 est ouverte "
                          "(après approbation, la recherche est faite sur ce protocole).")
    data = read_protocol(store).model_dump()
    changes: list[str] = []

    by_id = lambda rows: {row["id"]: row for row in rows}  # noqa: E731
    for fid, new in (facets or {}).items():
        row = by_id(data["facets"]).get(fid)
        if row is None:
            raise ReviewError(f"facette inconnue : {fid}")
        for key in ("label", "description", "blocking"):
            if key in new:
                value = new[key].strip() if isinstance(new[key], str) else new[key]
                if value != row[key]:
                    if key == "blocking":
                        changes.append(f"{fid} : {'bloquante' if row[key] else 'non bloquante'} → "
                                       f"{'bloquante' if value else 'non bloquante'}")
                    else:
                        changes.append(f"{fid} : {key} modifié")
                    row[key] = value
    all_criteria = by_id(data["criteria"]["inclusion"] + data["criteria"]["exclusion"])
    for cid, text in (criteria or {}).items():
        row = all_criteria.get(cid)
        if row is None:
            raise ReviewError(f"critère inconnu : {cid}")
        if text.strip() != row["text"]:
            changes.append(f"{cid} : texte modifié")
            row["text"] = text.strip()
    for cid, new in (concepts or {}).items():
        row = by_id(data["concepts"]).get(cid)
        if row is None:
            raise ReviewError(f"concept inconnu : {cid}")
        if "label" in new and new["label"].strip() != row["label"]:
            changes.append(f"{cid} : libellé modifié")
            row["label"] = new["label"].strip()
        if "terms" in new:
            terms = [t.strip() for t in new["terms"] if t.strip()]
            if terms != row["terms"]:
                changes.append(f"{cid} : termes modifiés")
                row["terms"] = terms
    if not changes:
        raise ReviewError("aucun changement à enregistrer.")
    try:
        Protocol.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise ReviewError(f"modification refusée, le protocole serait invalide ({where} : {first['msg']}). "
                          "Rien n'a été enregistré.") from exc
    store.write_artifact("protocol", Protocol, data)
    Trace(store.trace_path).log("protocol", "edited_by_human", by=by.strip(), why=why.strip(), changes=changes)
    return changes