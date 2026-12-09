"""Retrait de phrases par le relecteur, avant la porte G6.

Le relecteur choisit les phrases dans `runs/<run_id>/synthesis_exclusions.json` ; le programme ne fait qu'appliquer :
  - une phrase est retirée en entier, jamais réécrite ; rien n'est ajouté ;
  - chaque entrée donne un extrait de la phrase (`phrase`), une raison (`raison`) et un nom (`par`) ;
  - la phrase retirée reste dans l'artefact avec sa raison ; effacer l'entrée et relancer la rétablit ;
  - aucun appel LLM.
"""
import json
from pathlib import Path

FILE_NAME = "synthesis_exclusions.json"
MARK = "retirée par le relecteur"
MIN_FRAGMENT = 20  # un extrait trop court retirerait des phrases par accident
_FIELDS = ("phrase", "raison", "par")
# tirets typographiques et apostrophe courbe : le relecteur tape les caractères ordinaires
_TYPOGRAPHY = str.maketrans({**{code: "-" for code in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212)},
                             0x2019: "'"})


def _normalize(text: str) -> str:
    """Comparaison sans différences de tirets, d'apostrophes, d'espaces (insécables compris) ni de casse."""
    return " ".join(text.translate(_TYPOGRAPHY).split()).casefold()


def load_exclusions(run_dir: Path) -> list[dict]:
    """Liste vide si le fichier n'existe pas. Lève ValueError si le fichier est mal formé."""
    path = Path(run_dir) / FILE_NAME
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))  # -sig : PowerShell peut ajouter un BOM
    except (OSError, ValueError) as exc:
        raise ValueError(f"{FILE_NAME} illisible : {exc}") from exc
    if not isinstance(data, list):
        raise ValueError(f"{FILE_NAME} doit contenir une liste")
    result = []
    for number, entry in enumerate(data, start=1):
        if not isinstance(entry, dict) or any(not isinstance(entry.get(k), str) or not entry[k].strip() for k in _FIELDS):
            raise ValueError(f"{FILE_NAME}, entrée {number} : « phrase », « raison » et « par » sont obligatoires")
        if len(_normalize(entry["phrase"])) < MIN_FRAGMENT:
            raise ValueError(f"{FILE_NAME}, entrée {number} : extrait trop court (au moins {MIN_FRAGMENT} caractères)")
        result.append({k: entry[k].strip() for k in _FIELDS})
    return result


def removed_by_reviewer(sentence) -> bool:
    return sentence.status == "rejected" and any(p.startswith(MARK) for p in sentence.problems)


def restore(theme):
    """Annule les retraits enregistrés dans un thème du cache, pour réappliquer le fichier actuel."""
    if not any(removed_by_reviewer(s) for s in theme.sentences):
        return theme
    sentences = [s.model_copy(update={"status": "verified", "problems": []}) if removed_by_reviewer(s) else s
                 for s in theme.sentences]
    status = "partial" if any(s.status == "rejected" for s in sentences) else "written"
    return theme.model_copy(update={"sentences": sentences, "status": status, "note": ""})


def apply_exclusions(themes: list, exclusions: list[dict]) -> tuple[list, list[dict], list[str]]:
    """(thèmes filtrés, retraits effectués, extraits qui ne correspondent à aucune phrase)."""
    wanted = [(_normalize(e["phrase"]), e) for e in exclusions]
    used: set[int] = set()
    removed: list[dict] = []
    result = []
    for theme in themes:
        sentences, changed = [], False
        for sentence in theme.sentences:
            text = _normalize(sentence.text)
            matches = [i for i, (fragment, _) in enumerate(wanted) if fragment in text]
            if sentence.status != "verified" or not matches:
                sentences.append(sentence)
                continue
            used.update(matches)
            entry = wanted[matches[0]][1]
            sentences.append(sentence.model_copy(update={
                "status": "rejected", "problems": [f"{MARK} ({entry['par']}) : {entry['raison']}"]}))
            removed.append({"rq_id": theme.rq_id, "theme": theme.title, "text": sentence.text,
                            "reason": entry["raison"], "by": entry["par"]})
            changed = True
        if changed:
            kept = any(s.status == "verified" for s in sentences)
            theme = theme.model_copy(update={
                "sentences": sentences, "status": "partial" if kept else "abstained",
                "note": "" if kept else "toutes les phrases ont été retirées par le relecteur"})
        result.append(theme)
    unmatched = [e["phrase"] for i, (_, e) in enumerate(wanted) if i not in used]
    return result, removed, unmatched
