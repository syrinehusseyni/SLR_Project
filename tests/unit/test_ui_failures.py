"""Classement des échecs + reprise automatique bornée du lanceur. Faux stages, aucun réseau, aucune attente réelle."""
import json

import pytest
from pydantic import BaseModel

from slrresearch.core.config import Settings
from slrresearch.core.contract import StageResult
from slrresearch.orchestrator.pipeline import Step
from slrresearch.ui.failures import (BUDGET, CONFIG, HUMAN, RATE_LIMIT, TRANSIENT, UNEXPECTED, auto_max_calls, classify,
                                     format_wait, parse_wait_seconds)
from slrresearch.ui.launcher import RunLauncher


# -- logique pure ---------------------------------------------------------------------------
def test_parse_wait():
    assert parse_wait_seconds("Please try again in 1m40.5s.") == pytest.approx(101.5)
    assert parse_wait_seconds("try again in 20s") == 21
    assert parse_wait_seconds("try again in 350ms") == 5  # plancher
    assert parse_wait_seconds("try again in 2h") == 900  # plafond
    assert parse_wait_seconds("rien d'utile") == 60
    assert parse_wait_seconds("Retry-After: 30") == 31


def test_format_wait():
    assert format_wait(100) == "1 min 40"
    assert format_wait(120) == "2 min"
    assert format_wait(9.2) == "10 s"


def err(text, suppressed=False):
    return {"event": "llm_error", "data": {"error": text, "retry_suppressed": suppressed}}


def test_classify_categories():
    f = classify("10 appels sans réponse fiable", [err("RateLimitError: 429 try again in 1m40s", True)])
    assert f.category == RATE_LIMIT and f.wait_seconds == pytest.approx(101) and f.auto
    assert classify("Limite de débit atteinte pour x").category == RATE_LIMIT
    assert classify("10 appels sans réponse fiable; relance possible.", [err("JSONDecodeError")]).category == TRANSIENT
    assert classify("budget d'appels epuise (100/100)").category == BUDGET
    f = classify("le juge (a) doit différer de l'extracteur (a). Configurez le modèle juge dans .env.")
    assert f.category == CONFIG and not f.auto and f.button == ""
    assert classify("", exit_code=2).button == "review"
    assert classify("l'étape « screening » n'est pas terminée (waiting_human)", blocked=True).category == HUMAN
    f = classify("boom", unexpected=True)
    assert f.category == UNEXPECTED and f.button == "retry" and not f.auto
    assert classify("quelque chose d'imprévu").category == UNEXPECTED


def test_given_up_has_retry_button_and_no_auto():
    f = classify("Limite de débit").given_up()
    assert f.gave_up and f.button == "retry" and not f.auto


def test_auto_max_calls(tmp_path):
    assert auto_max_calls(tmp_path, "facet-evidence") is None  # rien à mesurer
    (tmp_path / "extraction.json").write_text(json.dumps({"papers": [{}] * 10}))
    (tmp_path / "facet_plan.json").write_text(json.dumps({"facets": [{}] * 8}))
    assert auto_max_calls(tmp_path, "facet-evidence") == 228  # 2 appels x 10 x 8, +30 %, +20
    assert auto_max_calls(tmp_path, "search") is None  # pas de règle sûre : on ne devine pas


# -- lanceur : reprise automatique ----------------------------------------------------------
STEPS = (Step("a", "art_a"), Step("b", "art_b", requires=("art_a",)))


class Dummy(BaseModel):
    x: int = 1


class Flaky:
    """Étape « b » : échoue `fails` fois avec `message`, puis réussit."""

    def __init__(self, key, artifact, plan, log):
        self.name, self.artifact, self.plan, self.log = key, artifact, plan, log

    def run(self, ctx):
        self.log.append(self.name)
        if self.name == "b" and self.plan["fails"] > 0:
            self.plan["fails"] -= 1
            if self.plan.get("raise"):
                raise RuntimeError("bug simulé")
            if self.plan.get("llm"):
                ctx.trace.log("llm", "llm_error", error=self.plan["llm"], retry_suppressed=self.plan.get("suppressed", False))
            return StageResult(status="failed", message=self.plan["message"])
        ctx.store.write_artifact(self.artifact, Dummy, {"x": 1})
        return StageResult(status="done", artifact=self.artifact)


def make(tmp_path, plan, **kw):
    log, slept, seen = [], [], []

    def builders_factory(progress=None):
        return {s.key: (lambda o, st, s=s: Flaky(s.key, s.artifact, plan, log)) for s in STEPS}

    def options_loader(path):
        opts = {"questions": {}, "a": {"max_calls": 10}, "b": {"max_calls": 10}}
        seen.append(opts)
        return opts

    launcher = RunLauncher(tmp_path, options_path="x.yaml", settings_loader=Settings, builders_factory=builders_factory,
                           options_loader=options_loader, make_model=lambda s, r: None, pipeline=STEPS,
                           sleep=slept.append, **kw)
    return launcher, log, slept, seen


def run(launcher):
    launcher.start("r1", None, None, "sujet")
    launcher.wait(10)
    return launcher.status()


def test_rate_limit_waits_then_resumes(tmp_path):
    plan = {"fails": 1, "message": "Limite de débit atteinte", "llm": "429 try again in 1m40s", "suppressed": True}
    launcher, log, slept, _ = make(tmp_path, plan)
    status = run(launcher)
    assert status.exit_code == 0 and status.resumes == 1 and status.failure is None
    assert slept == [pytest.approx(101)]
    assert log == ["a", "b", "b"]  # « a » n'est pas refaite
    text = "\n".join(status.lines)
    assert "cli.py" not in text and "Arrêt :" not in text


def test_transient_retries_then_gives_up_after_max(tmp_path):
    plan = {"fails": 99, "message": "3 appels sans réponse fiable", "llm": "JSONDecodeError"}
    launcher, log, slept, _ = make(tmp_path, plan, max_resumes=2)
    status = run(launcher)
    assert status.exit_code == 1 and status.resumes == 2 and len(slept) == 2
    assert status.failure.gave_up and status.failure.button == "retry"
    assert log.count("b") == 3


def test_total_wait_is_bounded(tmp_path):
    plan = {"fails": 99, "message": "Limite de débit", "llm": "try again in 10m", "suppressed": True}
    launcher, log, slept, _ = make(tmp_path, plan, max_total_wait=700)
    status = run(launcher)
    assert len(slept) == 1 and status.failure.gave_up  # 601 s puis la suivante dépasserait 700 s


def test_config_error_is_not_retried(tmp_path):
    plan = {"fails": 99, "message": "le juge (a) doit différer de l'extracteur (a). Configurez le modèle juge dans .env."}
    launcher, log, slept, _ = make(tmp_path, plan)
    status = run(launcher)
    assert status.exit_code == 1 and status.resumes == 0 and slept == []
    assert status.failure.category == CONFIG and status.failure.button == ""


def test_unexpected_error_offers_retry_without_auto(tmp_path):
    plan = {"fails": 1, "raise": True, "message": ""}
    launcher, log, slept, _ = make(tmp_path, plan)
    status = run(launcher)
    assert status.exit_code == 1 and status.resumes == 0
    assert status.failure.category == UNEXPECTED and status.failure.button == "retry"
    assert "bug simulé" in status.failure.technical
    # « Réessayer » : un nouveau lancement repart de l'étape en échec
    status = run(launcher)
    assert status.exit_code == 0 and log.count("a") == 1


def test_budget_is_doubled_on_resume(tmp_path):
    plan = {"fails": 1, "message": "budget d'appels epuise (10/10)"}
    launcher, log, slept, seen = make(tmp_path, plan)
    status = run(launcher)
    assert status.exit_code == 0 and status.resumes == 1
    assert seen[-1]["b"]["max_calls"] == 20 and seen[-1]["a"]["max_calls"] == 10


def test_stop_between_steps(tmp_path):
    plan = {"fails": 0, "message": ""}
    launcher, log, slept, _ = make(tmp_path, plan)
    orig = launcher._pass

    def stopping_pass(runner, steps, topic, job):
        job.stopping = True  # arrêt demandé avant la 2e étape
        return orig(runner, steps, topic, job)

    launcher._pass = stopping_pass
    status = run(launcher)
    assert status.exit_code == 130 and log == ["a"]
    assert any("Arrêt demandé" in line for line in status.lines)


def test_step_numbering_in_log(tmp_path):
    plan = {"fails": 0, "message": ""}
    launcher, *_ = make(tmp_path, plan)
    text = "\n".join(run(launcher).lines)
    assert "[1/2] a" in text and "[2/2] b" in text and "[1/1]" not in text




# -- budget « insuffisant » (étape studycards) et conseils en ligne de commande masqués ---------
STUDYCARDS_MSG = ("arrêt : budget d'appels insuffisant pour le papier W44 (5 appels nécessaires, 4 restants). "
                  "4 fiches sur 30 sont faites et conservées ; relancez la même commande avec un --max-calls plus grand pour reprendre.")


def test_insufficient_budget_message_is_classified_as_budget_and_has_no_cli_advice():
    from slrresearch.ui.failures import plain
    f = classify(STUDYCARDS_MSG)
    assert f.category == BUDGET and f.auto
    assert "--max" not in f.technical and "4 fiches sur 30" in f.technical
    assert "--max" not in plain("budget épuisé après 3 papiers sur 9 (x) : progression conservée, relancez avec --max-calls plus grand.")
    assert "--max" not in plain("30 papiers... Aucun appel n'a été fait. Augmentez --max-papers.")
    assert plain("Rien à retirer.") == "Rien à retirer."


def test_studycards_budget_is_computed_from_the_number_of_papers(tmp_path):
    (tmp_path / "extraction.json").write_text(json.dumps({"papers": [{}] * 30}))
    assert auto_max_calls(tmp_path, "studycards") == 215  # 5 champs x 30 x 1,3 + 20
    assert auto_max_calls(tmp_path / "vide", "studycards") is None


def test_budget_stop_in_studycards_resumes_with_a_doubled_budget(tmp_path):
    plan = {"fails": 1, "message": STUDYCARDS_MSG}
    launcher, log, slept, seen = make(tmp_path, plan)
    status = run(launcher)
    assert status.exit_code == 0 and status.resumes == 1
    assert "--max" not in "\n".join(status.lines)