"""Classement des échecs du pipeline en catégories, avec un texte simple et une action automatique.

Le Runner reste inchangé : on lit son message d'échec et les erreurs LLM de la trace (`llm_error`),
puis on décide quoi dire à l'utilisateur et si l'application peut reprendre toute seule.
Aucun appel réseau, aucune dépendance à Streamlit.
"""
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

RATE_LIMIT, TRANSIENT, BUDGET, CONFIG, HUMAN, UNEXPECTED, NO_RESULT = (
    "rate_limit", "transient", "budget", "config", "human", "unexpected", "no_result")
AUTO_CATEGORIES = (RATE_LIMIT, TRANSIENT, BUDGET)  # seules catégories où l'application reprend toute seule

DEFAULT_RATE_WAIT = 60.0
MIN_WAIT, MAX_WAIT = 5.0, 900.0
TRANSIENT_WAIT = 10.0


@dataclass(frozen=True)
class Failure:
    category: str
    title: str
    advice: str
    technical: str = ""
    wait_seconds: float = 0.0
    button: str = ""          # "retry" | "review" | "settings" | "report" | "" (aucun)
    gave_up: bool = False     # reprises automatiques épuisées

    @property
    def auto(self) -> bool:
        return self.category in AUTO_CATEGORIES and not self.gave_up

    def given_up(self) -> "Failure":
        text = {RATE_LIMIT: "La limite du fournisseur persiste. Réessayez dans quelques minutes.",
                TRANSIENT: "Le modèle ne répond toujours pas correctement. Réessayez dans quelques minutes.",
                BUDGET: "Le budget reste insuffisant malgré les augmentations automatiques."}[self.category]
        return Failure(self.category, self.title, text, self.technical, 0.0, "retry", True)


# -- lecture de la durée d'attente donnée par le fournisseur ---------------------------------
_MS = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*ms", re.I)
_HMS = re.compile(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:(\d+(?:\.\d+)?)s)?", re.I)
_RETRY_AFTER = re.compile(r"retry[- ]after\W+(\d+(?:\.\d+)?)", re.I)


def parse_wait_seconds(text: str) -> float:
    """Délai demandé par le fournisseur (ex. « try again in 1m40.5s »), borné ; 60 s si inconnu."""
    seconds = None
    m = _MS.search(text)
    if m:
        seconds = float(m.group(1)) / 1000
    else:
        m = _HMS.search(text)
        if m and any(m.groups()):
            h, mi, s = m.groups()
            seconds = int(h or 0) * 3600 + int(mi or 0) * 60 + float(s or 0)
        else:
            m = _RETRY_AFTER.search(text)
            if m:
                seconds = float(m.group(1))
    if seconds is None:
        return DEFAULT_RATE_WAIT
    return min(max(seconds + 1.0, MIN_WAIT), MAX_WAIT)


def format_wait(seconds: float) -> str:
    seconds = max(0, int(math.ceil(seconds)))
    if seconds >= 60:
        minutes, rest = divmod(seconds, 60)
        return f"{minutes} min {rest:02d}" if rest else f"{minutes} min"
    return f"{seconds} s"


# -- lecture de la trace ----------------------------------------------------------------------
def recent_llm_errors(events: list[dict], since: int = 0) -> list[dict]:
    return [e for e in events[since:] if e.get("event") == "llm_error"]


def last_llm_errors_text(events: list[dict], limit: int = 5) -> list[str]:
    """Dernières erreurs LLM lisibles (pour le bloc « détails techniques »)."""
    out = []
    for e in recent_llm_errors(events)[-limit:]:
        data = e.get("data", {})
        out.append(f"{e.get('ts', '')} {data.get('error', '')}")
    return out


def llm_error_lines(trace_path: Path, limit: int = 10) -> list[str]:
    """Dernières erreurs LLM d'un run (lignes illisibles de la trace ignorées ; fichier absent = liste vide)."""
    events = []
    try:
        with Path(trace_path).open(encoding="utf-8") as f:
            for line in f:
                if '"llm_error"' in line:
                    try:
                        events.append(json.loads(line))
                    except ValueError:
                        continue
    except OSError:
        return []
    return last_llm_errors_text(events, limit)


# -- classement -------------------------------------------------------------------------------
_CONFIG_WORDS = ("configurez", "option invalide", "aucun constructeur", "api key", "api_key", "clé", "cle api",
                 "variable d'environnement", "non configur", "doit différer", "fichier d'options", "modèle introuvable")
_BUDGET_WORDS = ("budget d'appels epuise", "budget de temps epuise", "budget de tokens epuise", "budget d'appels épuisé",
                 "budget d'appels insuffisant", "budget épuisé", "budget epuise")

# Phrases des étapes qui renvoient l'utilisateur vers la ligne de commande : masquées dans l'interface.
_CLI_HINT = re.compile(r"[;,.]?\s*(?:relancez|augmentez)[^.]*--max-[a-z-]+[^.]*\.?", re.I)


_CLI_WORDS = ((re.compile(r"\(?\s*(?:python\s+)?cli\.py\s+close[^)]*\)?", re.I), "la page Revue"),
              (re.compile(r"relancez la même commande", re.I), "reprenez"),
              (re.compile(r"[;,.]?\s*relancez avec --force[^.]*\.?", re.I), "."),
              (re.compile(r"--max-papers", re.I), "la limite d'articles"),
              (re.compile(r"--max-calls", re.I), "le budget d'appels"))


def plain(text: str) -> str:
    """Retire ou remplace les renvois à la ligne de commande : l'interface gère budgets et reprises elle-même."""
    cleaned = _CLI_HINT.sub(".", text)
    for pattern, replacement in _CLI_WORDS:
        cleaned = pattern.sub(replacement, cleaned)
    return re.sub(r"\.{2,}", ".", cleaned).strip()


# Arrêts dus aux DONNÉES du run (rien trouvé, décision refusée...) : aucune reprise automatique ne peut les résoudre.
# Chacun dit en français ce qui s'est passé et ce que l'utilisateur peut faire DANS l'application.
# (sous-chaînes en minuscules, relevées dans les messages réels des étapes)
_NO_RESULT = (
    (("aucun papier inclus au screening",), "Aucun article n'a été retenu au screening",
     "Augmentez « Résultats par requête » dans la page Réglages, ou créez un nouveau run avec un sujet plus large.", "settings"),
    (("aucun résultat récupéré",), "La recherche n'a rien trouvé",
     "Les sources n'ont renvoyé aucun article. Réessayez ; si cela se répète, élargissez le sujet dans un nouveau run.", "retry"),
    (("aucun pdf téléchargé", "aucun papier extrait", "aucun papier n'a pu être extrait", "aucun article extrait"),
     "Aucun texte d'article exploitable",
     "Les PDF n'ont pas pu être récupérés ou lus. Déposez les PDF manquants dans la page Revue (porte G3), puis reprenez.",
     "review"),
    (("aucune preuve acceptée",), "Aucune preuve vérifiée à synthétiser",
     "Les preuves ont été rejetées ou manquent. Traitez les points ouverts dans la page Revue, ou augmentez le nombre "
     "d'articles (page Réglages) dans un nouveau run.", "review"),
    (("aucune phrase n'a passé le contrôle des citations",), "Aucune phrase de la synthèse n'a pu être vérifiée",
     "Réessayez ; si cela se répète, augmentez le nombre d'articles dans un nouveau run.", "retry"),
    (("aucune phrase ne contient",), "Une phrase retirée n'existe plus dans le brouillon",
     "Ouvrez la page Rapport et ajustez la liste des phrases retirées.", "report"),
    (("refusé en g1", "g1 refusée", "n'est pas approuvée", "rejetée en g6", "rejeté en g6"),
     "Une décision humaine a refusé la suite",
     "Une décision refusée ne peut pas être rouverte : créez un nouveau run.", ""),
)
# Arrêts après lesquels une reprise est utile : le travail déjà fait est conservé.
_RETRY_SIGNS = ("sans réponse fiable", "appel llm", "timeout", "en erreur", "incomplètes", "interrompu",
                "reprise possible", "relance possible", "seront retentées", "erreur llm")


def classify(message: str, llm_errors: list[dict] | None = None, blocked: bool = False,
             exit_code: int = 1, unexpected: bool = False) -> Failure:
    """message = texte d'échec du Runner (ou de l'exception) ; llm_errors = erreurs LLM de ce passage."""
    llm_errors = llm_errors or []
    message = plain(message)
    low = message.lower()
    technical = "\n".join([message] + [str((e.get("data") or {}).get("error", "")) for e in llm_errors[-5:]]).strip()

    if exit_code == 2:
        return Failure(HUMAN, "Une décision humaine est nécessaire",
                       "Des points attendent votre validation dans la page « Revue ». Ensuite, reprenez le pipeline.",
                       technical, button="review")
    if unexpected:
        return Failure(UNEXPECTED, "Une erreur inattendue s'est produite",
                       "Vous pouvez réessayer. Si cela se répète, signalez-le à l'administrateur.", technical,
                       button="retry")
    rate = [e for e in llm_errors if (e.get("data") or {}).get("retry_suppressed")]
    if rate or "limite de débit" in low or "rate limit" in low or "429" in low:
        source = " ".join(str((e.get("data") or {}).get("error", "")) for e in rate) or message
        wait = parse_wait_seconds(source)
        return Failure(RATE_LIMIT, "Limite du fournisseur atteinte",
                       "Le fournisseur d'IA limite le nombre de requêtes. L'application attend puis reprend toute seule.",
                       technical, wait_seconds=wait)
    if any(w in low for w in _BUDGET_WORDS):
        return Failure(BUDGET, "Budget d'appels atteint pour cette étape",
                       "L'application augmente le budget et reprend toute seule.", technical)
    for needles, title, advice, button in _NO_RESULT:
        if any(n in low for n in needles):
            return Failure(NO_RESULT, title, advice, technical, button=button)
    if any(w in low for w in _CONFIG_WORDS):
        return Failure(CONFIG, "Configuration du serveur incomplète",
                       "Contactez l'administrateur : ce réglage ne peut pas être corrigé depuis l'application.",
                       technical)
    if blocked:
        if "waiting_human" in low or "rejet" in low:
            return Failure(HUMAN, "Une décision humaine est nécessaire",
                           "Un point doit être traité dans la page « Revue » avant de continuer.", technical,
                           button="review")
        return Failure(UNEXPECTED, "Une erreur inattendue s'est produite",
                       "Vous pouvez réessayer. Si cela se répète, signalez-le à l'administrateur.", technical,
                       button="retry")
    if llm_errors or any(sign in low for sign in _RETRY_SIGNS):
        return Failure(TRANSIENT, "Réponse du modèle indisponible ou illisible",
                       "L'application réessaie automatiquement.", technical, wait_seconds=TRANSIENT_WAIT)
    return Failure(UNEXPECTED, "Une erreur inattendue s'est produite",
                   "Vous pouvez réessayer. Si cela se répète, signalez-le à l'administrateur.", technical,
                   button="retry")


# -- budgets automatiques ---------------------------------------------------------------------
SAFETY_FACTOR = 1.3
SAFETY_MARGIN = 20


def _count(path: Path, key: str) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        value = data.get(key) if isinstance(data, dict) else None
        return len(value) if isinstance(value, list) else 0
    except (OSError, ValueError):
        return 0


def auto_max_calls(artifacts_dir: Path, step_key: str) -> int | None:
    """Budget d'appels calculé d'après la taille du run, ou None si on n'a pas de règle sûre pour cette étape.

    facet-evidence : 2 appels (extraction + juge) par couple (article × facette), avec marge.
    studycards : 1 appel par champ de fiche (5) et par article extrait, avec marge.
    """
    if step_key == "studycards":
        from slrresearch.extraction.study_card import FIELDS
        papers = _count(artifacts_dir / "extraction.json", "papers")
        if papers:
            return math.ceil(len(FIELDS) * papers * SAFETY_FACTOR) + SAFETY_MARGIN
    if step_key == "facet-evidence":
        papers = _count(artifacts_dir / "extraction.json", "papers")
        facets = _count(artifacts_dir / "facet_plan.json", "facets")
        if papers and facets:
            return math.ceil(2 * papers * facets * SAFETY_FACTOR) + SAFETY_MARGIN
    return None