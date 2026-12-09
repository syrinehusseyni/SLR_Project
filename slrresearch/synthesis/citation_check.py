"""Contrôle déterministe de chaque phrase de la synthèse (niveaux 1 et 2 du contrôle de fidélité).

Une phrase est `verified` seulement si :
  1. elle cite au moins une preuve, et toutes les preuves citées sont autorisées pour ce thème ;
  2. chaque nombre de la phrase figure dans la valeur ou la citation d'une preuve citée (0,82 = 0.82 ; 82 % = 0,82) ;
  3. toute étude nommée dans la phrase est aussi citée.
Un identifiant d'étude est reconnu même si le LLM l'écrit avec des tirets typographiques (U+2010, U+2011, etc.).
`verified` veut dire « la phrase passe ces contrôles automatiques », pas « la conclusion est vraie » ni « le raisonnement est juste ».
Le niveau 3 (un juge LLM qui lit chaque phrase contre ses preuves) n'est pas fait ici : la relecture G6 le remplace.
"""
import re

from slrresearch.core.schemas.synthesis import EvidenceItem, Sentence

_NUMBER = re.compile(r"(?<![\w])(\d+(?:[.,]\d+)?)(\s*%)?")
_BRACKETS = re.compile(r"\s*\[[^\]]*\]")
# Un caractère remplacé par un caractère : trait d'union, insécable, tirets demi-cadratin et cadratin, signe moins.
_DASHES = str.maketrans({code: "-" for code in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212)})


def numbers_in(text: str) -> set[float]:
    """Nombres d'un texte, virgule ou point décimal ; un nombre suivi de % est aussi compté en fraction (82 % -> 0,82)."""
    found: set[float] = set()
    for digits, percent in _NUMBER.findall(text):
        number = float(digits.replace(",", "."))
        found.add(number)
        if percent:
            found.add(round(number / 100, 10))
    return found


def _number_supported(number: float, allowed: set[float]) -> bool:
    return any(abs(number - other) < 1e-9 for other in allowed)


def _split_names(text: str, known_paper_ids: set[str]) -> tuple[list[str], str]:
    """(études nommées dans le texte, texte sans leurs identifiants). Les tirets sont normalisés pour la comparaison
    seulement : la phrase affichée n'est pas modifiée."""
    stripped = text.translate(_DASHES)
    names = []
    for paper_id in sorted(known_paper_ids, key=lambda p: (-len(p), p)):  # le plus long d'abord
        wanted = paper_id.translate(_DASHES)
        if wanted in stripped:
            names.append(paper_id)
            stripped = stripped.replace(wanted, " ")
    return names, stripped


def check_sentences(raw: list[dict], items: dict[str, EvidenceItem], known_paper_ids: set[str]) -> list[Sentence]:
    """`items` = preuves autorisées pour ce thème, par identifiant. Les crochets écrits par le LLM sont retirés :
    les citations affichées sont ajoutées par le programme à partir des preuves."""
    result = []
    for entry in raw:
        text = _BRACKETS.sub("", str(entry.get("text", ""))).strip()
        ids = [str(e).strip() for e in entry.get("evidence_ids", []) if str(e).strip()]
        ids = list(dict.fromkeys(ids))
        problems = []
        if not text:
            problems.append("phrase vide")
        if not ids:
            problems.append("aucune preuve citée")
        unknown = [e for e in ids if e not in items]
        if unknown:
            problems.append("preuve non autorisée pour ce thème : " + ", ".join(unknown))
        cited = [items[e] for e in ids if e in items]
        if cited and text:
            evidence_text = " ".join(f"{item.value} {item.quote}" for item in cited)
            allowed = numbers_in(evidence_text)
            names, stripped = _split_names(text, known_paper_ids)
            missing = sorted({n for n in numbers_in(stripped) if not _number_supported(n, allowed)})
            if missing:
                problems.append("nombre absent des preuves citées : " + ", ".join(f"{n:g}" for n in missing))
            cited_papers = {item.paper_id for item in cited}
            not_cited = sorted(p for p in names if p not in cited_papers)
            if not_cited:
                problems.append("étude nommée mais non citée : " + ", ".join(not_cited))
        result.append(Sentence(text=text or "(vide)", evidence_ids=ids,
                               status="rejected" if problems else "verified", problems=problems))
    return result


def render_citations(ids: list[str], items: dict[str, EvidenceItem]) -> str:
    """[paper_id, p. N] pour une preuve trouvée ; [paper_id, non rapporté] pour une absence ; sans doublon."""
    parts: list[str] = []
    for evidence_id in ids:
        item = items[evidence_id]
        if item.kind == "not_reported":
            label = f"{item.paper_id}, non rapporté"
        elif item.page:
            label = f"{item.paper_id}, p. {item.page}"
        else:
            label = item.paper_id
        if label not in parts:
            parts.append(label)
    return " ".join(f"[{part}]" for part in parts)