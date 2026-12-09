"""Réglages d'un run modifiables depuis l'interface (budgets, pauses, seuils...), stockés DANS le dossier du run.

Fichier : runs/<run>/ui_settings.json. Seules les valeurs que l'utilisateur a changées y sont écrites ; tout le reste
vient des valeurs par défaut (stages.DEFAULT_OPTIONS + configs/run_options.yaml). Chaque réglage a un type et des
bornes : une valeur hors bornes est refusée avant d'être écrite. Aucun appel réseau, aucune dépendance à Streamlit.
"""
import json
import os
from dataclasses import dataclass
from typing import Any

from slrresearch.core.errors import SLRError
from slrresearch.core.store import RunStore
from slrresearch.orchestrator.pipeline import PIPELINE
from slrresearch.ui.overview import STAGE_LABELS

FILE_NAME = "ui_settings.json"


class SettingsError(SLRError):
    """Réglage invalide ou fichier de réglages illisible."""


@dataclass(frozen=True)
class SettingField:
    group: str
    step: str
    option: str
    label: str
    kind: str            # "int" | "float"
    low: float
    high: float
    help: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return (self.step, self.option)


def _fields() -> tuple[SettingField, ...]:
    out: list[SettingField] = []
    for s in PIPELINE:
        out.append(SettingField("Budgets d'appels LLM", s.key, "max_calls", STAGE_LABELS.get(s.key, s.key), "int", 1, 5000,
                                "Nombre maximal d'appels pour cette étape. Si l'étape s'arrête faute de budget, "
                                "l'application le double toute seule."))
    out.append(SettingField("Recherche", "search", "results_per_query", "Résultats par requête", "int", 5, 200,
                            "Plus de résultats = plus d'articles à examiner (donc plus d'appels et plus de temps)."))
    out.append(SettingField("Passages utilisés", "studycards", "top_k", "Fiches d'étude : passages par champ", "int", 1, 20))
    out.append(SettingField("Passages utilisés", "facet-evidence", "top_k", "Preuves par facette : passages par champ", "int", 1, 10))
    for step in ("screening", "download", "studycards", "fidelity", "facet-evidence", "quality", "synthesis"):
        out.append(SettingField("Pauses entre appels (secondes)", step, "pause", STAGE_LABELS.get(step, step), "float", 0, 120,
                                "Une pause plus longue évite d'atteindre la limite du fournisseur."))
    out.append(SettingField("Seuils", "screening", "min_confidence", "Screening : confiance minimale", "float", 0, 1,
                            "Sous ce seuil, l'article est envoyé à la revue humaine."))
    out.append(SettingField("Seuils", "quality", "review_confidence", "Qualité : confiance de relecture", "float", 0, 1))
    out.append(SettingField("Screening : nouvelles tentatives", "screening", "retries", "Nombre de tentatives", "int", 0, 5))
    out.append(SettingField("Screening : nouvelles tentatives", "screening", "retry_wait", "Attente entre tentatives (s)", "float", 0, 300))
    return tuple(out)


FIELDS = _fields()
_BY_KEY = {f.key: f for f in FIELDS}


def field_for(step: str, option: str) -> SettingField | None:
    return _BY_KEY.get((step, option))


def validate_value(f: SettingField, raw: Any) -> int | float:
    """Convertit et contrôle une valeur ; SettingsError (message clair) si le type ou les bornes ne vont pas."""
    try:
        if isinstance(raw, bool):
            raise ValueError
        value = int(raw) if f.kind == "int" else float(raw)
        if f.kind == "int" and float(raw) != value:
            raise ValueError
    except (TypeError, ValueError):
        raise SettingsError(f"« {f.label} » ({f.step}) : un nombre {'entier ' if f.kind == 'int' else ''}est attendu.") from None
    if not f.low <= value <= f.high:
        raise SettingsError(f"« {f.label} » ({f.step}) : la valeur doit être entre {f.low:g} et {f.high:g}.")
    return value


def _path(store: RunStore):
    return store.run_dir / FILE_NAME


def load_overrides(store: RunStore) -> dict[tuple[str, str], int | float]:
    path = _path(store)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        raw = data["options"]
        if not isinstance(raw, dict):
            raise TypeError
    except (OSError, ValueError, KeyError, TypeError):
        raise SettingsError("Les réglages de ce run sont illisibles : rétablissez les valeurs par défaut "
                            "dans la page Réglages.") from None
    out: dict[tuple[str, str], int | float] = {}
    for step, options in raw.items():
        for option, value in (options or {}).items():
            f = field_for(step, option)
            if f is not None:  # option inconnue : ignorée, jamais transmise au Runner
                out[f.key] = validate_value(f, value)
    return out


def save_overrides(store: RunStore, overrides: dict[tuple[str, str], int | float]) -> None:
    """Écriture atomique (fichier temporaire puis remplacement) : jamais de fichier à moitié écrit."""
    nested: dict[str, dict[str, Any]] = {}
    for (step, option), value in sorted(overrides.items()):
        nested.setdefault(step, {})[option] = value
    path = _path(store)
    if not nested:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": 1, "options": nested}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def reset_overrides(store: RunStore) -> None:
    _path(store).unlink(missing_ok=True)


def update_overrides(store: RunStore, new_values: dict[tuple[str, str], Any],
                     shown: dict[tuple[str, str], Any]) -> list[str]:
    """Enregistre ce que l'utilisateur a CHANGÉ par rapport à ce qui était affiché. Renvoie la liste des changements.

    Une valeur inchangée n'est pas écrite (elle reste « par défaut », donc le calcul automatique des budgets continue
    de s'appliquer). Toutes les valeurs sont validées AVANT d'écrire quoi que ce soit.
    """
    current = load_overrides(store)
    updated = dict(current)
    changes: list[str] = []
    for key, raw in new_values.items():
        f = _BY_KEY.get(key)
        if f is None:
            raise SettingsError(f"réglage inconnu : {key[0]}.{key[1]}")
        value = validate_value(f, raw)
        if value != validate_value(f, shown[key]):
            updated[key] = value
            changes.append(f"{f.label} ({f.step}) : {validate_value(f, shown[key]):g} → {value:g}")
    save_overrides(store, updated)
    return changes


def apply_overrides(options: dict[str, dict], overrides: dict[tuple[str, str], int | float]) -> set[tuple[str, str]]:
    """Écrase les options du Runner avec les réglages de l'utilisateur ; renvoie les clés effectivement appliquées."""
    applied = set()
    for (step, option), value in overrides.items():
        if step in options:
            options[step][option] = value
            applied.add((step, option))
    return applied