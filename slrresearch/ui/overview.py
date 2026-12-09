"""Vue d'ensemble d'un run pour l'interface : LECTURE SEULE. Aucune décision de pipeline n'est refaite ici.

L'état de chaque étape vient de `Runner.load_state` et la prochaine action de `Runner.decide` (les mêmes que la commande
`run`), pour que l'écran et le CLI ne puissent pas se contredire.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

from slrresearch.core.config import Settings
from slrresearch.core.schemas.run import RunState
from slrresearch.core.store import RunStore
from slrresearch.hitl.queue import ReviewItem, ReviewQueue
from slrresearch.hitl.decisions import DecisionLog
from slrresearch.orchestrator.pipeline import PIPELINE
from slrresearch.orchestrator.runner import Runner

STAGE_LABELS = {
    "questions": "Questions de recherche", "protocol": "Protocole (G1)", "search": "Recherche",
    "screening": "Screening (G2)", "download": "Téléchargement des PDF (G3)", "extraction": "Extraction du texte",
    "studycards": "Fiches d'étude", "fidelity": "Fidélité des citations", "facet-plan": "Plan des facettes (G1)",
    "facet-evidence": "Preuves par facette", "facet-matrix": "Matrice étude × facette (G5)",
    "quality": "Qualité (G4)", "synthesis": "Synthèse et rapport (G6)",
}
STATE_LABELS = {"done": "terminée", "waiting_human": "attend une décision", "failed": "échec",
                "running": "en cours / interrompue", "pending": "à faire"}
_RUN_ID = re.compile(r"^[A-Za-z0-9_\-]+$")


def valid_run_id(run_id: str) -> bool:
    return bool(_RUN_ID.match(run_id or ""))


def list_runs(root: str | Path) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and valid_run_id(p.name))


def open_queue(store: RunStore) -> ReviewQueue:
    return ReviewQueue(store.hitl_path, DecisionLog(store.run_dir / "decisions.jsonl"))


@dataclass
class StageRow:
    key: str
    label: str
    state: str          # done | waiting_human | failed | running | pending
    state_label: str
    next_action: str    # texte lisible : ce que ferait « Lancer » pour cette étape
    error: str = ""
    open_items: int = 0


@dataclass
class RunOverview:
    run_id: str
    topic: str
    stages: list[StageRow]
    open_items: list[ReviewItem]
    report_final: bool
    report_draft: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def finished(self) -> bool:
        return all(s.state == "done" for s in self.stages)

    def open_by_gate(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.open_items:
            counts[item.gate] = counts.get(item.gate, 0) + 1
        return counts


def run_overview(store: RunStore) -> RunOverview:
    runner = Runner(store, Settings.from_env({}), {}, out=lambda _msg: None)  # lecture : aucun builder, aucun appel
    state: RunState = runner.load_state()
    queue = runner.queue
    open_items = [i for gate in ("G1", "G2", "G3", "G4", "G5", "G6") for i in queue.open_items(gate)]
    rows: list[StageRow] = []
    blocked_by_previous = False
    for step in PIPELINE:
        decision = runner.decide(step, state)
        entry = state.stages.get(step.key)
        if decision.action == "skip":
            code = "done"
        elif entry is not None and entry.state in ("waiting_human", "failed", "running"):
            code = entry.state
        else:
            code = "pending"
        if blocked_by_previous and decision.action != "skip":
            action = "après l'étape précédente"
        else:
            action = {"run": "sera lancée : ", "skip": "ignorée : ", "blocked": "bloquée : "}[decision.action] + decision.reason
        if decision.action == "run":
            blocked_by_previous = True
        rows.append(StageRow(
            key=step.key, label=STAGE_LABELS.get(step.key, step.key), state=code, state_label=STATE_LABELS[code],
            next_action=action, error=entry.error if entry else "",
            open_items=sum(1 for i in open_items if i.gate in step.gates)))
    synthesis_state = next(r.state for r in rows if r.key == "synthesis")
    final = (store.run_dir / "report.md").exists()
    warnings = []
    if final and synthesis_state != "done":
        warnings.append("report.md date d'une version précédente : la synthèse n'est pas terminée, ne l'utilisez pas "
                        "avant la fin de l'étape « synthesis ».")
    return RunOverview(run_id=store.run_id, topic=state.topic, stages=rows, open_items=open_items, report_final=final,
                       report_draft=(store.run_dir / "report_draft.md").exists(), warnings=warnings)