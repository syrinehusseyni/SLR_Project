"""Fabrique des vraies etapes pour le runner + options par defaut + fichier d'options.

Les valeurs par defaut REPRENNENT celles de la commande CLI de chaque etape (y compris
retrieval_mode « hybrid » et on_missing « unavailable ») : les empreintes de cache dependent
de ces reglages, un autre reglage ferait refaire des appels LLM.

Options d'une etape = arguments de son constructeur + budget (`max_calls`, `max_tokens`,
`max_seconds`). Le fichier d'options (YAML) peut les remplacer etape par etape.
"""
import os
from pathlib import Path
from typing import Callable, Mapping

import yaml
from dotenv import dotenv_values

from slrresearch.core.config import Settings
from slrresearch.core.errors import ConfigError
from slrresearch.download.agent import DownloadSettings
from slrresearch.download.stage import DownloadStage
from slrresearch.evidence.facet_evidence import FacetEvidenceStage
from slrresearch.evidence.facet_matrix import FacetMatrixStage
from slrresearch.evidence.facet_plan import FacetPlanStage
from slrresearch.evidence.fidelity import FidelityStage
from slrresearch.extraction.card_stage import DEFAULT_TOP_K, StudyCardStage
from slrresearch.extraction.stage import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, ExtractionStage
from slrresearch.orchestrator.pipeline import PIPELINE, normalize_key
from slrresearch.protocol.questions_stage import QuestionsStage
from slrresearch.protocol.stage import ProtocolStage
from slrresearch.quality.stage import QualityStage
from slrresearch.screening.stage import ScreeningStage
from slrresearch.search.sources import SearchConfig
from slrresearch.search.stage import SearchStage
from slrresearch.synthesis.stage import SynthesisStage

DEFAULT_OPTIONS: dict[str, dict] = {
    "questions": {"max_calls": 40, "n_questions": 3},
    "protocol": {"max_calls": 40, "year_from": None},
    "search": {"max_calls": 40, "results_per_query": 50},
    "screening": {"max_calls": 600, "min_confidence": 0.6, "pause": 0.0, "retries": 2, "retry_wait": 20.0},
    "download": {"max_calls": 400, "max_http_calls": 400, "max_mb": 50.0, "min_title_coverage": 0.7,
                 "pause": 1.0, "on_missing": "unavailable"},
    "extraction": {"max_calls": 40, "chunk_size": DEFAULT_CHUNK_SIZE, "chunk_overlap": DEFAULT_CHUNK_OVERLAP},
    "studycards": {"max_calls": 100, "top_k": DEFAULT_TOP_K, "retrieval_mode": "hybrid", "pause": 0.0},
    "fidelity": {"max_calls": 60, "pause": 0.0},
    "facet-plan": {"max_calls": 40},
    "facet-evidence": {"max_calls": 100, "top_k": 3, "retrieval_mode": "hybrid", "pause": 2.1},
    "facet-matrix": {"max_calls": 40},
    "quality": {"max_calls": 20, "pause": 2.1, "review_confidence": 0.75},
    "synthesis": {"max_calls": 40, "pause": 2.1},
}

JUDGE_MESSAGE = ("le juge ({judge}) doit différer de l'extracteur ({extractor}). "
                 "Configurez le modèle juge dans .env.")


def _show(index, total, label, status) -> None:
    print(f"    [{index}/{total}] {label} : {status}", flush=True)


def _make(cls, options: Mapping, **extra):
    """Construit une etape ; une option inconnue (faute de frappe) devient une erreur claire."""
    try:
        return cls(**{**options, **extra})
    except TypeError as exc:
        raise ConfigError(f"option invalide pour l'étape {cls.__name__} : {exc}") from exc


def _check_judge(settings: Settings) -> None:
    if not settings.judge_is_independent:
        raise ConfigError(JUDGE_MESSAGE.format(judge=settings.model_for("judge"),
                                               extractor=settings.model_for("extraction")))


def build_builders(env: Mapping[str, str] | None = None, transport=None, progress: Callable | None = _show) -> dict:
    """Un constructeur par etape : builder(options, settings) -> etape prete a `run(ctx)`.

    Rien n'est construit avant d'etre necessaire (ex. la config de recherche n'est lue que si
    l'etape `search` doit tourner).
    """
    def environment() -> Mapping[str, str]:
        return env if env is not None else {**dotenv_values(".env"), **os.environ}

    def questions(o, s):
        o = dict(o)
        topic = o.pop("topic", None)
        if not topic:
            raise ConfigError("l'étape « questions » exige --topic (ou « topic » dans le fichier d'options)")
        n = o.pop("n_questions", 3)
        if o:
            raise ConfigError(f"option invalide pour l'étape questions : {sorted(o)}")
        return QuestionsStage(topic, n)

    def protocol(o, s):
        return _make(ProtocolStage, o)

    def search(o, s):
        return _make(SearchStage, o, config=SearchConfig.from_env(environment()), transport=transport)

    def screening(o, s):
        return _make(ScreeningStage, o, progress=progress)

    def download(o, s):
        o = dict(o)
        max_mb = o.pop("max_mb", 50.0)
        coverage = o.pop("min_title_coverage", 0.7)
        settings_dl = DownloadSettings(max_bytes=int(max_mb * 1024 * 1024), min_title_coverage=coverage)
        return _make(DownloadStage, o, config=SearchConfig.from_env(environment()), settings=settings_dl,
                     progress=progress, transport=transport)

    def extraction(o, s):
        return _make(ExtractionStage, o, progress=progress)

    def studycards(o, s):
        return _make(StudyCardStage, o, progress=progress)

    def fidelity(o, s):
        _check_judge(s)
        return _make(FidelityStage, o)

    def facet_plan(o, s):
        return _make(FacetPlanStage, o)

    def facet_evidence(o, s):
        return _make(FacetEvidenceStage, o)

    def facet_matrix(o, s):
        return _make(FacetMatrixStage, o)

    def quality(o, s):
        _check_judge(s)
        return _make(QualityStage, o, progress=progress)

    def synthesis(o, s):
        return _make(SynthesisStage, o, progress=progress)

    return {"questions": questions, "protocol": protocol, "search": search, "screening": screening,
            "download": download, "extraction": extraction, "studycards": studycards, "fidelity": fidelity,
            "facet-plan": facet_plan, "facet-evidence": facet_evidence, "facet-matrix": facet_matrix,
            "quality": quality, "synthesis": synthesis}


def load_options(path: str | Path | None, defaults: Mapping[str, Mapping] = DEFAULT_OPTIONS) -> dict[str, dict]:
    """Options par defaut, remplacees etape par etape par le fichier YAML s'il existe.

    Fichier absent = options par defaut (pas d'erreur). Etape inconnue = erreur claire.
    """
    merged = {key: dict(value) for key, value in defaults.items()}
    if path is None or not Path(path).exists():
        return merged
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"fichier d'options illisible ({path}) : {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"fichier d'options invalide ({path}) : un dictionnaire « étape: options » est attendu")
    valid = {s.key for s in PIPELINE}
    for raw_key, value in data.items():
        key = normalize_key(str(raw_key))
        if key not in valid:
            raise ConfigError(f"fichier d'options : étape inconnue « {raw_key} » (possibles : {', '.join(sorted(valid))})")
        if value is None:
            continue
        if not isinstance(value, dict):
            raise ConfigError(f"fichier d'options : « {raw_key} » doit contenir des options « nom: valeur »")
        merged[key].update(value)
    return merged