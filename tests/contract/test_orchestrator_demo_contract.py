"""Contrat de l'orchestrateur avec les VRAIS artefacts d'un run (par defaut runs/demo), sur une COPIE temporaire.

Verifie : chaque artefact du pipeline se relit avec son vrai schema, et le runner, en apercu, ne relance rien
sur un run termine. Ignore si le run est absent. Autre run : SLR_CONTRACT_RUN_DIR=runs\\mon_run
Lancer : python -m pytest tests\\contract -q
"""
import os
import shutil
from pathlib import Path

import pytest

from slrresearch.core.config import Settings
from slrresearch.core.schemas.documents import DocumentsOutcome
from slrresearch.core.schemas.extraction import ExtractionOutcome
from slrresearch.core.schemas.facet_evidence import FacetEvidenceOutcome
from slrresearch.core.schemas.facet_matrix import FacetMatrixOutcome
from slrresearch.core.schemas.facet_plan import FacetPlanOutcome
from slrresearch.core.schemas.fidelity import FidelityOutcome
from slrresearch.core.schemas.protocol import QuestionsOutcome
from slrresearch.core.schemas.protocol_plan import Protocol
from slrresearch.core.schemas.quality import QualityOutcome
from slrresearch.core.schemas.screening import ScreeningOutcome
from slrresearch.core.schemas.search import SearchOutcome
from slrresearch.core.schemas.study_card import StudyCardsOutcome
from slrresearch.core.schemas.synthesis import SynthesisOutcome
from slrresearch.core.store import RunStore
from slrresearch.orchestrator.pipeline import PIPELINE
from slrresearch.orchestrator.runner import EXIT_DONE, Runner
from slrresearch.orchestrator.stages import build_builders

SCHEMAS = {"questions": QuestionsOutcome, "protocol": Protocol, "search": SearchOutcome, "screening": ScreeningOutcome,
           "documents": DocumentsOutcome, "extraction": ExtractionOutcome, "study_cards": StudyCardsOutcome,
           "fidelity": FidelityOutcome, "facet_plan": FacetPlanOutcome, "facet_evidence": FacetEvidenceOutcome,
           "facet_matrix": FacetMatrixOutcome, "quality": QualityOutcome, "synthesis": SynthesisOutcome}
EXTRA_FILES = ("hitl.jsonl", "decisions.jsonl", "synthesis_exclusions.json")


def run_dir() -> Path:
    default = Path(__file__).resolve().parents[2] / "runs" / "demo"
    return Path(os.environ.get("SLR_CONTRACT_RUN_DIR") or default)


needs_run = pytest.mark.skipif(not (run_dir() / "artifacts").is_dir(), reason="run absent (runs/demo)")


def test_every_pipeline_artifact_has_a_schema():
    assert set(SCHEMAS) == {step.artifact for step in PIPELINE}


def copy_run(tmp_path) -> RunStore:
    source = run_dir()
    target = tmp_path / source.name
    shutil.copytree(source / "artifacts", target / "artifacts")  # copie2 : garde les dates des fichiers
    for name in EXTRA_FILES:
        if (source / name).exists():
            shutil.copy2(source / name, target / name)
    return RunStore(tmp_path, source.name)


@needs_run
def test_every_artifact_of_the_run_validates_with_its_real_schema(tmp_path):
    store = copy_run(tmp_path)
    for name, schema in SCHEMAS.items():
        assert store.exists(name), f"artefact absent : {name}"
        store.read_artifact(name, schema)  # leve ArtifactInvalid si le fichier ne respecte plus le schema


@needs_run
def test_dry_run_on_a_finished_run_launches_nothing(tmp_path):
    store = copy_run(tmp_path)
    lines: list[str] = []
    runner = Runner(store, Settings(), build_builders(env={}), out=lines.append)
    report = runner.dry_run([step for step in PIPELINE])
    assert report.exit_code == EXIT_DONE, "\n".join(lines)
    assert len(report.outcomes) == len(PIPELINE)
    assert all("ignorée" in line for line in lines if line.startswith("[")), "\n".join(lines)