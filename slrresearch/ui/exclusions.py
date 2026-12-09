"""Retrait de phrases par le relecteur (G6) : écrit `synthesis_exclusions.json`, comme le ferait la main.

L'interface ne réécrit jamais une phrase : elle choisit une phrase EXISTANTE de la synthèse et note la raison.
Le fichier est validé par le même code que l'étape (`load_exclusions`) ; en cas d'erreur, l'ancien contenu est rétabli.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

from slrresearch.core.errors import SLRError
from slrresearch.core.schemas.synthesis import SynthesisOutcome
from slrresearch.synthesis.exclusions import FILE_NAME, load_exclusions


@dataclass
class SentenceRef:
    rq_id: str
    theme: str
    text: str


def list_exclusions(run_dir: Path) -> list[dict]:
    return load_exclusions(Path(run_dir))


def verified_sentences(store) -> list[SentenceRef]:
    """Phrases encore dans le texte (statut « verified ») : les seules qu'on peut retirer."""
    try:
        outcome = store.read_artifact("synthesis", SynthesisOutcome)
    except SLRError:
        return []
    return [SentenceRef(t.rq_id, t.title, s.text) for t in outcome.themes for s in t.sentences if s.status == "verified"]


def _write(run_dir: Path, entries: list[dict]) -> None:
    path = Path(run_dir) / FILE_NAME
    previous = path.read_bytes() if path.exists() else None
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    try:
        load_exclusions(Path(run_dir))  # même validation que l'étape
    except ValueError:
        if previous is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(previous)
        raise


def add_exclusion(run_dir: Path, phrase: str, raison: str, par: str) -> None:
    entries = list_exclusions(run_dir)
    entries.append({"phrase": phrase, "raison": raison, "par": par})
    _write(Path(run_dir), entries)


def remove_exclusion(run_dir: Path, index: int) -> None:
    entries = list_exclusions(run_dir)
    if not 0 <= index < len(entries):
        raise ValueError(f"entrée inconnue : {index}")
    del entries[index]
    _write(Path(run_dir), entries)