"""Lancement du runner depuis l'interface, en arrière-plan (les appels LLM durent plusieurs minutes).

Aucune logique de pipeline ici : on construit le MÊME Runner que `python cli.py run` (réglages, constructeurs d'étapes,
options) et on appelle `runner.run` / `runner.dry_run`. Garde-fou : un seul lancement à la fois dans le processus
(les limites de débit des API s'appliquent à l'organisation, pas à la page).
"""
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from slrresearch.core.config import build_model, load_settings
from slrresearch.core.errors import SLRError
from slrresearch.core.store import RunStore
from slrresearch.orchestrator.pipeline import PIPELINE, select_steps
from slrresearch.orchestrator.runner import Runner
from slrresearch.orchestrator.stages import build_builders, load_options
from slrresearch.ui.run_settings import apply_overrides, load_overrides
from slrresearch.ui.failures import (BUDGET, CONFIG, UNEXPECTED, Failure, auto_max_calls, classify, plain,
                                     recent_llm_errors)

DEFAULT_OPTIONS_PATH = "configs/run_options.yaml"
# Reprise automatique : exception VOLONTAIRE à la règle « un essai par étape » de l'étape 10, appliquée ici
# (interface) et bornée. Le Runner, lui, ne boucle jamais.
MAX_AUTO_RESUMES = 5
MAX_TOTAL_WAIT = 3600.0
BUDGET_BOOST = 2
# Lignes du Runner qui parlent de terminal : l'interface les remplace par ses propres messages.
_HIDDEN_PREFIXES = ("Terminé :", "Arrêt :", "Puis fermez")
_INDEX = re.compile(r"^\[1/1\]")


class LaunchRefused(SLRError):
    """Lancement impossible (déjà un lancement en cours, étapes invalides, réglages manquants...)."""


@dataclass
class JobStatus:
    run_id: str = ""
    running: bool = False
    exit_code: int | None = None
    error: str = ""                       # bug inattendu dans le thread (le runner note déjà les échecs d'étape)
    lines: list[str] = field(default_factory=list)
    failure: Failure | None = None        # dernier échec classé (None si tout va bien)
    waiting_until: float | None = None    # horodatage (time.time) de la fin de la pause automatique
    resumes: int = 0                      # reprises automatiques déjà faites
    stopping: bool = False                # arrêt demandé : l'étape en cours se termine, puis on s'arrête


class RunLauncher:
    def __init__(self, root: str | Path, options_path: str | Path | None = DEFAULT_OPTIONS_PATH,
                 settings_loader: Callable = load_settings, builders_factory: Callable = build_builders,
                 options_loader: Callable = load_options, make_model: Callable = build_model,
                 pipeline=PIPELINE, sleep: Callable[[float], None] | None = None,
                 clock: Callable[[], float] = time.time, max_resumes: int = MAX_AUTO_RESUMES,
                 max_total_wait: float = MAX_TOTAL_WAIT):
        self.root = Path(root)
        self.options_path = options_path
        self.settings_loader = settings_loader
        self.builders_factory = builders_factory
        self.options_loader = options_loader
        self.make_model = make_model
        self.pipeline = pipeline
        self.clock = clock
        self.max_resumes = max_resumes
        self.max_total_wait = max_total_wait
        self._stop = threading.Event()
        self._sleep = sleep or (lambda seconds: self._stop.wait(seconds))  # pause interrompue par « Arrêter »
        self._lock = threading.Lock()
        self._job: JobStatus | None = None
        self._thread: threading.Thread | None = None

    # -- construction du runner (identique au CLI) -----------------------------
    def _runner(self, run_id: str, topic: str, out: Callable[[str], None],
                boosts: dict[str, int] | None = None) -> Runner:
        try:
            store = RunStore(self.root, run_id)
        except ValueError as exc:
            raise LaunchRefused(str(exc)) from exc
        settings = self.settings_loader()
        options = self.options_loader(self.options_path)
        if topic:
            options["questions"]["topic"] = topic
        # Réglages choisis dans l'interface pour CE run : ils priment sur les valeurs par défaut.
        chosen = apply_overrides(options, load_overrides(store))
        # Budgets automatiques : on ne baisse jamais une valeur existante, on la relève si le run est grand.
        # Un budget réglé à la main dans l'interface n'est pas recalculé.
        for key in options:
            auto = auto_max_calls(store.artifact_path("state").parent, key)
            if auto is not None and (key, "max_calls") not in chosen:
                options[key]["max_calls"] = max(options[key].get("max_calls", 0), auto)
        for key, factor in (boosts or {}).items():
            if key in options and options[key].get("max_calls"):
                options[key]["max_calls"] = options[key]["max_calls"] * factor

        def progress(index, total, label, status):
            out(f"    [{index}/{total}] {label} : {status}")

        builders = self.builders_factory(progress=progress)
        return Runner(store, settings, builders, options, make_model=self.make_model, out=out, pipeline=self.pipeline)

    def _steps(self, from_step: str | None, until_step: str | None):
        try:
            return select_steps(from_step or None, until_step or None, None, self.pipeline)
        except ValueError as exc:
            raise LaunchRefused(str(exc)) from exc

    # -- état ------------------------------------------------------------------
    def status(self) -> JobStatus:
        """Dernier lancement (ou état vide). Copie : sûre à lire pendant que le thread écrit."""
        job = self._job
        if job is None:
            return JobStatus()
        return JobStatus(job.run_id, job.running, job.exit_code, job.error, list(job.lines), job.failure,
                         job.waiting_until, job.resumes, job.stopping)

    def is_running(self) -> bool:
        return bool(self._job and self._job.running)

    def request_stop(self) -> None:
        """« Arrêter après l'étape en cours » : l'étape en cours finit, les suivantes ne sont pas lancées."""
        if self.is_running():
            self._job.stopping = True
            self._stop.set()

    # -- aperçu : aucun appel LLM ni réseau --------------------------------------
    def preview(self, run_id: str, from_step: str | None = None, until_step: str | None = None, topic: str = "") -> tuple[list[str], int]:
        lines: list[str] = []
        runner = self._runner(run_id, topic, lines.append)
        report = runner.dry_run(self._steps(from_step, until_step), topic=topic)
        return lines, report.exit_code

    def _out(self, job: JobStatus) -> Callable[[str], None]:
        def out(line: str) -> None:
            if line.startswith(_HIDDEN_PREFIXES):
                return  # messages du Runner qui parlent de terminal : remplacés par ceux de l'interface
            job.lines.append(plain(_INDEX.sub(f"[{self._position}/{self._total}]", line)))
        return out

    # -- une passe : les étapes une par une, pour pouvoir s'arrêter entre deux --------
    def _pass(self, runner: Runner, steps, topic: str, job: JobStatus) -> tuple[int, str, bool]:
        """Renvoie (code de sortie, message d'échec, étape bloquée ?)."""
        for index, step in enumerate(steps, 1):
            if job.stopping and index > 1:
                job.lines.append("Arrêt demandé : les étapes suivantes ne sont pas lancées.")
                return 130, "", False
            self._position = index
            report = runner.run([step], topic=topic)
            if report.exit_code != 0:
                last = report.outcomes[-1] if report.outcomes else None
                return report.exit_code, (last.message if last else ""), bool(last and last.status == "blocked")
        return 0, "", False

    def _work(self, job: JobStatus, runner: Runner, steps, topic: str) -> None:
        waited, boosts = 0.0, {}
        seen_trace = len(runner.trace.read())
        while True:
            job.failure, job.waiting_until = None, None
            unexpected, message, blocked = False, "", False
            try:
                code, message, blocked = self._pass(runner, steps, topic, job)
            except KeyboardInterrupt:
                code = 130
            except Exception as exc:  # noqa: BLE001 - bug inattendu : le Runner l'a noté dans l'état
                code, unexpected, message = 1, True, f"{type(exc).__name__}: {exc}"
                job.error = message
            events = runner.trace.read()
            errors = recent_llm_errors(events, seen_trace)
            seen_trace = len(events)
            if code in (0, 130):
                job.exit_code = code
                if code == 0:
                    job.lines.append("Terminé : toutes les étapes demandées sont faites.")
                return
            failure = classify(message, errors, blocked, code, unexpected)
            job.failure = failure
            if code == 2:
                job.lines.append("En attente : des points doivent être validés dans la page « Revue ».")
                job.exit_code = 2
                return
            if not failure.auto:
                job.exit_code = 1
                return
            if job.resumes >= self.max_resumes or waited + failure.wait_seconds > self.max_total_wait or job.stopping:
                job.failure = failure.given_up()
                job.exit_code = 1
                return
            # pause (interruptible), puis reprise : seules les étapes non terminées sont relancées
            job.resumes += 1
            if failure.category == BUDGET:
                failed_key = self._failed_step_key(runner)
                if failed_key:
                    boosts[failed_key] = boosts.get(failed_key, 1) * BUDGET_BOOST
            wait = failure.wait_seconds
            waited += wait
            job.waiting_until = self.clock() + wait
            job.lines.append(f"Pause automatique ({int(wait)} s) puis reprise {job.resumes}/{self.max_resumes}.")
            if wait:
                self._sleep(wait)
            job.waiting_until = None
            if job.stopping:
                job.lines.append("Arrêt demandé pendant la pause.")
                job.exit_code = 130
                job.failure = None
                return
            try:
                runner = self._runner(job.run_id, topic, self._out(job), boosts)
            except SLRError as exc:
                job.failure = classify(str(exc), exit_code=1)
                if job.failure.category not in (CONFIG, UNEXPECTED):
                    job.failure = Failure(CONFIG, "Configuration du serveur incomplète",
                                          "Contactez l'administrateur.", str(exc))
                job.exit_code = 1
                return

    @staticmethod
    def _failed_step_key(runner: Runner) -> str:
        from slrresearch.core.schemas.run import RunState
        try:
            state = runner.store.read_artifact("state", RunState)
        except SLRError:
            return ""
        return next((k for k, v in state.stages.items() if v.state == "failed"), "")

    # -- lancement ---------------------------------------------------------------
    def start(self, run_id: str, from_step: str | None = None, until_step: str | None = None, topic: str = "") -> None:
        with self._lock:
            if self.is_running():
                raise LaunchRefused(f"un lancement est déjà en cours (run « {self._job.run_id} ») : attendez sa fin")
            job = JobStatus(run_id=run_id, running=True)

            self._position, self._total = 1, 1
            runner = self._runner(run_id, topic, self._out(job))  # erreurs de réglage : levées ici, avant le thread
            steps = self._steps(from_step, until_step)
            self._total = len(steps)
            self._stop.clear()
            self._job = job

            def work():
                try:
                    self._work(job, runner, steps, topic)
                except BaseException as exc:  # noqa: BLE001 - le thread ne doit jamais mourir en silence
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.lines.append(f"ERREUR INATTENDUE : {job.error}")
                    job.failure = classify(job.error, unexpected=True)
                    job.exit_code = 1
                finally:
                    job.running = False

            self._thread = threading.Thread(target=work, name=f"slr-run-{run_id}", daemon=True)
            self._thread.start()

    def wait(self, timeout: float | None = None) -> None:
        """Pour les tests : attend la fin du thread."""
        if self._thread is not None:
            self._thread.join(timeout)