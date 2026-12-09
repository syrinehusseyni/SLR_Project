"""Runner : enchaine les etapes dans l'ordre fixe, s'arrete aux portes humaines, reprend.

Principes (voir aussi le message de l'etape 10) :
  * La VERITE, ce sont les artefacts et hitl.jsonl. `artifacts/state.json` est la memoire du
    dernier passage de chaque etape (surtout : waiting_human / failed). Si le fichier manque ou
    est casse, le runner le reconstruit : une etape dont l'artefact existe et sans point ouvert
    est « adoptee » comme terminee.
  * Le runner ne duplique aucune logique d'etape : il appelle les memes classes que le CLI,
    fabriquees par les `builders` (voir stages.py). Les tests y mettent de faux stages.
  * Un seul essai par etape et par lancement : jamais de boucle automatique sur un echec.
  * Une decision humaine (rejet G6 compris) arrete le runner ; il ne contourne rien.
  * Chaque etape a son propre budget (appels, tokens, secondes).
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from slrresearch.core.budgets import Budget
from slrresearch.core.config import Settings, build_model
from slrresearch.core.contract import build_context
from slrresearch.core.errors import ArtifactInvalid, ConfigError, SLRError
from slrresearch.core.schemas.run import RunState, StageStatus
from slrresearch.core.store import RunStore
from slrresearch.core.trace import Trace
from slrresearch.hitl.decisions import DecisionLog
from slrresearch.hitl.queue import ReviewQueue
from slrresearch.orchestrator.gates import format_item, open_items_for, unexpected_open_items
from slrresearch.orchestrator.pipeline import PIPELINE, Step, producer_of

BUDGET_KEYS = ("max_calls", "max_tokens", "max_seconds")
DEFAULT_MAX_CALLS = 40
# Un artefact est « plus recent » que la sortie d'une etape s'il l'est de plus de 2 s : evite de
# relancer pour rien des fichiers copies ensemble (dates a quelques fractions de seconde pres).
STALE_TOLERANCE_SECONDS = 2.0

EXIT_DONE, EXIT_FAILED, EXIT_WAITING, EXIT_INTERRUPTED = 0, 1, 2, 130

Builder = Callable[[dict, Settings], object]


@dataclass
class Decision:
    action: str  # "run" | "skip" | "blocked"
    reason: str


@dataclass
class StepOutcome:
    key: str
    action: str  # "run" | "skip" | "blocked" | "dry"
    status: str  # "done" | "waiting_human" | "failed" | "skipped" | "blocked" | "dry"
    reason: str = ""
    message: str = ""
    review_ids: list[str] = field(default_factory=list)


@dataclass
class RunReport:
    outcomes: list[StepOutcome] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    exit_code: int = EXIT_DONE


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Runner:
    def __init__(self, store: RunStore, settings: Settings, builders: dict[str, Builder],
                 options: dict[str, dict] | None = None, make_model=build_model, out: Callable[[str], None] = print,
                 pipeline: tuple[Step, ...] = PIPELINE, now: Callable[[], str] = _utc_now):
        self.store = store
        self.settings = settings
        self.builders = builders
        self.options = options or {}
        self.make_model = make_model
        self.out = out
        self.pipeline = pipeline
        self.now = now
        self.trace = Trace(store.trace_path)
        self.queue = ReviewQueue(store.hitl_path, DecisionLog(store.run_dir / "decisions.jsonl"))

    # -- etat ----------------------------------------------------------------
    def load_state(self, topic: str = "") -> RunState:
        try:
            state = self.store.read_artifact("state", RunState)
        except SLRError as exc:  # absent ou casse : on reconstruit depuis les artefacts
            if isinstance(exc, ArtifactInvalid):
                self.out(f"ATTENTION : state.json illisible, reconstruit depuis les artefacts ({exc})")
            state = RunState(run_id=self.store.run_id)
        if topic and not state.topic:
            state = state.model_copy(update={"topic": topic})
        return state

    def _save(self, state: RunState) -> None:
        self.store.write_artifact("state", RunState, state)

    # -- decision pour une etape ---------------------------------------------
    def _stale_inputs(self, step: Step) -> list[str]:
        out_time = self.store.artifact_path(step.artifact).stat().st_mtime
        stale = []
        for name in step.requires:
            path = self.store.artifact_path(name)
            if path.exists() and path.stat().st_mtime > out_time + STALE_TOLERANCE_SECONDS:
                stale.append(name)
        for name in step.extra_inputs:
            path = self.store.run_dir / name
            if path.exists() and path.stat().st_mtime > out_time + STALE_TOLERANCE_SECONDS:
                stale.append(name)
        return stale

    def decide(self, step: Step, state: RunState) -> Decision:
        missing = [a for a in step.requires if not self.store.exists(a)]
        if missing:
            return Decision("blocked", "entrée absente : " + ", ".join(missing))
        for artifact in step.requires:
            producer = producer_of(artifact, self.pipeline)
            entry = state.stages.get(producer.key) if producer else None
            if entry and entry.state in ("waiting_human", "failed", "running"):
                return Decision("blocked", f"l'étape « {producer.key} » n'est pas terminée ({entry.state})")

        entry = state.stages.get(step.key)
        has_artifact = self.store.exists(step.artifact)
        adopted = False
        if entry is None or entry.state == "pending":
            if not has_artifact:
                return Decision("run", "à faire")
            if open_items_for(self.queue, step.gates):
                return Decision("run", "points de revue ouverts : reprise")
            adopted = True
        elif entry.state == "done":
            if not has_artifact:
                return Decision("run", "artefact absent : à refaire")
        else:
            reasons = {"waiting_human": "reprise après décision humaine",
                       "failed": "nouvel essai après un échec",
                       "running": "passage précédent interrompu : reprise"}
            return Decision("run", reasons[entry.state])

        stale = self._stale_inputs(step)
        if stale:
            return Decision("run", "entrée modifiée depuis le dernier passage : " + ", ".join(stale))
        return Decision("skip", "adoptée depuis les artefacts existants" if adopted else "déjà terminée")

    # -- apercu sans execution -----------------------------------------------
    def dry_run(self, steps: list[Step], topic: str = "") -> RunReport:
        state = self.load_state(topic)
        report = RunReport()
        total = len(steps)
        previous_will_run = False
        for index, step in enumerate(steps, 1):
            if previous_will_run:
                self.out(f"[{index}/{total}] {step.key} : à examiner après l'étape précédente (ses entrées vont changer)")
                report.outcomes.append(StepOutcome(step.key, "dry", "dry", "dépend de l'étape précédente"))
                continue
            decision = self.decide(step, state)
            label = {"run": "SERAIT LANCÉE", "skip": "ignorée", "blocked": "BLOQUÉE"}[decision.action]
            self.out(f"[{index}/{total}] {step.key} : {label} ({decision.reason})")
            report.outcomes.append(StepOutcome(step.key, "dry", "dry", decision.reason))
            if decision.action == "blocked":
                report.exit_code = EXIT_FAILED
                break
            previous_will_run = decision.action == "run"
        self.out("Aperçu seulement : aucune étape n'a été lancée, aucun appel LLM ni réseau.")
        return report

    # -- execution -----------------------------------------------------------
    def run(self, steps: list[Step], topic: str = "") -> RunReport:
        state = self.load_state(topic)
        report = RunReport()
        total = len(steps)
        for index, step in enumerate(steps, 1):
            decision = self.decide(step, state)
            if decision.action == "skip":
                self.out(f"[{index}/{total}] {step.key} : ignorée ({decision.reason})")
                self.trace.log("orchestrator", "step_skipped", step=step.key, reason=decision.reason)
                if step.key not in state.stages:  # adoption : on la memorise
                    state.stages[step.key] = StageStatus(name=step.key, state="done", artifact=step.artifact)
                    self._save(state)
                report.outcomes.append(StepOutcome(step.key, "skip", "skipped", decision.reason))
                continue
            if decision.action == "blocked":
                self.out(f"[{index}/{total}] {step.key} : BLOQUÉE ({decision.reason})")
                self.trace.log("orchestrator", "step_blocked", step=step.key, reason=decision.reason)
                report.outcomes.append(StepOutcome(step.key, "blocked", "blocked", decision.reason, decision.reason))
                report.exit_code = EXIT_FAILED
                break
            outcome = self._execute(step, state, index, total, decision.reason, report)
            report.outcomes.append(outcome)
            if outcome.status == "waiting_human":
                report.exit_code = EXIT_WAITING
                break
            if outcome.status == "failed":
                report.exit_code = EXIT_FAILED
                break
        self.trace.log("orchestrator", "run_stopped", exit_code=report.exit_code,
                       steps=[(o.key, o.status) for o in report.outcomes])
        self._print_end(report)
        return report

    def _execute(self, step: Step, state: RunState, index: int, total: int, reason: str, report: RunReport) -> StepOutcome:
        self.out(f"[{index}/{total}] {step.key} : lancement ({reason})")
        options = dict(self.options.get(step.key, {}))
        budget_args = {k: options.pop(k) for k in BUDGET_KEYS if k in options}
        status = state.stages.get(step.key) or StageStatus(name=step.key)
        status = status.model_copy(update={"state": "running", "started_at": self.now(), "finished_at": "",
                                           "error": ""})
        state.stages[step.key] = status
        self._save(state)
        self.trace.log("orchestrator", "step_started", step=step.key, reason=reason)

        def finish(new_state: str, artifact: str = "", error: str = "") -> None:
            state.stages[step.key] = status.model_copy(update={
                "state": new_state, "artifact": artifact or status.artifact,
                "finished_at": self.now(), "error": error})
            self._save(state)

        try:
            builder = self.builders.get(step.key)
            if builder is None:
                raise ConfigError(f"aucun constructeur pour l'étape {step.key}")
            stage = builder(options, self.settings)
            budget = Budget(max_calls=budget_args.get("max_calls", DEFAULT_MAX_CALLS),
                            max_seconds=budget_args.get("max_seconds"), max_tokens=budget_args.get("max_tokens"))
            ctx = build_context(self.store, self.settings, budget=budget, make_model=self.make_model)
            result = stage.run(ctx)
        except (SLRError, ValueError) as exc:
            finish("failed", error=str(exc))
            self.trace.log("orchestrator", "step_finished", step=step.key, status="failed", message=str(exc))
            self.out(f"  ÉCHEC : {exc}")
            return StepOutcome(step.key, "run", "failed", reason, str(exc))
        except KeyboardInterrupt:
            finish("failed", error="interrompu par l'utilisateur")
            self.trace.log("orchestrator", "step_finished", step=step.key, status="failed", message="interrompu")
            raise
        except Exception as exc:  # bug inattendu : on le note dans l'etat puis on le laisse remonter
            finish("failed", error=f"erreur inattendue : {type(exc).__name__}: {exc}")
            self.trace.log("orchestrator", "step_finished", step=step.key, status="failed",
                           message=f"{type(exc).__name__}: {exc}")
            raise

        expected = {i.id for i in result.review_items}
        finish(result.status, artifact=result.artifact, error=result.message if result.status == "failed" else "")
        self.trace.log("orchestrator", "step_finished", step=step.key, status=result.status,
                       artifact=result.artifact, review=sorted(expected), message=result.message)

        for item in unexpected_open_items(self.queue, step.gates, expected):
            report.warnings.append(f"point ouvert non demandé par « {step.key} » à ce passage : {format_item(item)}")
        if result.status != "done":
            stale = [f for f in step.final_outputs if (self.store.run_dir / f).exists()]
            for name in stale:
                report.warnings.append(f"{name} existe mais date d'une version précédente : ne l'utilisez pas "
                                       f"avant la fin de l'étape « {step.key} »")
        if result.status == "done":
            self.out(f"  terminée : artefact « {result.artifact} »" + (f" ({result.message})" if result.message else ""))
        elif result.status == "waiting_human":
            self.out(f"  EN ATTENTE d'une décision humaine ({len(expected)} point(s)) :")
            for item in result.review_items:
                self.out(f"    - {format_item(item)}")
        else:
            self.out(f"  ÉCHEC : {result.message}")
        return StepOutcome(step.key, "run", result.status, reason, result.message, sorted(expected))

    # -- fin -----------------------------------------------------------------
    def _print_end(self, report: RunReport) -> None:
        for warning in report.warnings:
            self.out(f"ATTENTION : {warning}")
        if report.exit_code == EXIT_DONE:
            self.out("Terminé : toutes les étapes demandées sont faites.")
        elif report.exit_code == EXIT_WAITING:
            self.out(f"Arrêt : décision humaine requise. Voir : python cli.py gates --run-id {self.store.run_id}")
            self.out(f"Puis fermez chaque point (python cli.py close ...) et relancez : python cli.py run --run-id {self.store.run_id}")
        else:
            self.out(f"Arrêt : échec ou étape bloquée. Corrigez la cause puis relancez : python cli.py run --run-id {self.store.run_id}")