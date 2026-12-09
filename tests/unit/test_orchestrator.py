"""Orchestrateur : pipeline, portes, runner. Faux stages et faux LLM : aucun reseau, aucun cout."""
import os
import time

import pytest
from pydantic import BaseModel

from slrresearch.core.config import Settings
from slrresearch.core.contract import StageResult
from slrresearch.core.errors import BudgetExceeded
from slrresearch.core.schemas.run import RunState
from slrresearch.orchestrator.gates import open_items_for, unexpected_open_items
from slrresearch.orchestrator.pipeline import PIPELINE, Step, find_step, producer_of, select_steps
from slrresearch.orchestrator.runner import EXIT_DONE, EXIT_FAILED, EXIT_WAITING, Runner


class Dummy(BaseModel):
    x: int = 1


MINI = (
    Step("a", "art_a"),
    Step("b", "art_b", requires=("art_a",), gates=("G2",)),
    Step("c", "art_c", requires=("art_b",), gates=("G6",), extra_inputs=("hand.json",), final_outputs=("report.md",)),
)


class ScriptedStage:
    """Faux stage : ecrit son artefact, ouvre des points de revue, ou echoue, selon le script."""

    def __init__(self, key, artifact, script, calls, gate=None):
        self.name, self.artifact, self.script, self.calls, self.gate = key, artifact, script, calls, gate

    def run(self, ctx):
        self.calls.append(self.name)
        action = self.script.get(self.name, "done")
        if callable(action):
            action = action(ctx)
        if action == "done":
            ctx.store.write_artifact(self.artifact, Dummy, {"x": 1})
            return StageResult(status="done", artifact=self.artifact)
        if action == "waiting":
            ctx.store.write_artifact(self.artifact, Dummy, {"x": 1})
            item = ctx.queue.open_item(self.gate, "thing", self.name, "a relire")
            return StageResult(status="waiting_human", artifact=self.artifact, review_items=[item])
        if action == "failed":
            return StageResult(status="failed", message="panne simulée")
        if action == "budget":
            raise BudgetExceeded("budget d'appels epuise (1/1)")
        raise AssertionError(action)


@pytest.fixture
def setup(store):
    calls, script = [], {}
    gates = {"a": None, "b": "G2", "c": "G6"}
    builders = {s.key: (lambda o, st, s=s: ScriptedStage(s.key, s.artifact, script, calls, gates[s.key])) for s in MINI}
    out = []
    runner = Runner(store, Settings(), builders, pipeline=MINI, make_model=lambda s, r: None, out=out.append)
    return runner, calls, script, out


def state_of(store):
    return store.read_artifact("state", RunState)


def set_mtime(path, seconds_from_now):
    t = time.time() + seconds_from_now
    os.utime(path, (t, t))


# -- pipeline ------------------------------------------------------------------
def test_pipeline_has_the_13_stages_in_fixed_order():
    keys = [s.key for s in PIPELINE]
    assert keys == ["questions", "protocol", "search", "screening", "download", "extraction", "studycards", "fidelity",
                    "facet-plan", "facet-evidence", "facet-matrix", "quality", "synthesis"]


def test_every_required_artifact_is_produced_by_an_earlier_step():
    seen = set()
    for step in PIPELINE:
        assert set(step.requires) <= seen, step.key
        seen.add(step.artifact)


def test_find_step_accepts_underscores_and_rejects_unknown():
    assert find_step("facet_evidence").key == "facet-evidence"
    assert find_step("study_cards").key == "studycards"
    with pytest.raises(ValueError, match="etape inconnue"):
        find_step("nope")


def test_select_steps_from_until_only():
    assert [s.key for s in select_steps("quality", "synthesis")] == ["quality", "synthesis"]
    assert [s.key for s in select_steps(until_key="protocol")] == ["questions", "protocol"]
    assert [s.key for s in select_steps(only_key="search")] == ["search"]
    with pytest.raises(ValueError, match="--only"):
        select_steps("quality", only_key="search")
    with pytest.raises(ValueError, match="apres"):
        select_steps("synthesis", "quality")
    assert producer_of("documents").key == "download"


# -- portes ----------------------------------------------------------------------
def test_gates_helpers(store):
    from slrresearch.hitl.queue import ReviewQueue

    q = ReviewQueue(store.hitl_path)
    q.open_item("G4", "quality", "p1", "r")
    q.open_item("G6", "synthesis", "h1", "r")
    assert [i.id for i in open_items_for(q, ("G6",))] == ["G6:synthesis:h1"]
    assert [i.id for i in unexpected_open_items(q, ("G4", "G6"), {"G6:synthesis:h1"})] == ["G4:quality:p1"]


# -- runner : deroulement normal ---------------------------------------------------
def test_full_run_then_second_run_does_nothing(setup, store):
    runner, calls, script, out = setup
    report = runner.run(list(MINI))
    assert report.exit_code == EXIT_DONE and calls == ["a", "b", "c"]
    assert {k: v.state for k, v in state_of(store).stages.items()} == {"a": "done", "b": "done", "c": "done"}
    calls.clear()
    set_mtime(store.artifact_path("art_a"), -60)  # dates coherentes : sorties plus recentes que les entrees
    set_mtime(store.artifact_path("art_b"), -50)
    set_mtime(store.artifact_path("art_c"), -40)
    assert runner.run(list(MINI)).exit_code == EXIT_DONE and calls == []


def test_stops_at_open_gate_then_resumes_after_decision(setup, store):
    runner, calls, script, out = setup
    script["b"] = "waiting"
    report = runner.run(list(MINI))
    assert report.exit_code == EXIT_WAITING and calls == ["a", "b"]
    assert report.outcomes[-1].review_ids == ["G2:thing:b"]
    assert state_of(store).stages["b"].state == "waiting_human"

    calls.clear()
    set_mtime(store.artifact_path("art_a"), -60)
    runner.queue.close_item("G2:thing:b", "approved", "moi", "relu")
    script["b"] = "done"
    report = runner.run(list(MINI))
    assert report.exit_code == EXIT_DONE and calls == ["b", "c"]  # a est ignoree, b reprend, c suit
    assert state_of(store).stages["b"].state == "done"


def test_failed_step_stops_and_is_retried_once_per_launch(setup, store):
    runner, calls, script, out = setup
    script["b"] = "failed"
    assert runner.run(list(MINI)).exit_code == EXIT_FAILED
    assert calls == ["a", "b"]  # un seul essai, pas de boucle
    assert state_of(store).stages["b"].state == "failed" and "panne" in state_of(store).stages["b"].error
    calls.clear()
    set_mtime(store.artifact_path("art_a"), -60)
    assert runner.run(list(MINI)).exit_code == EXIT_FAILED and calls == ["b"]  # nouvel essai au lancement suivant
    script["b"] = "done"
    calls.clear()
    assert runner.run(list(MINI)).exit_code == EXIT_DONE and calls == ["b", "c"]


def test_budget_exceeded_is_a_failed_step_not_a_crash(setup, store):
    runner, calls, script, out = setup
    script["a"] = "budget"
    report = runner.run(list(MINI))
    assert report.exit_code == EXIT_FAILED and "budget" in report.outcomes[0].message
    assert state_of(store).stages["a"].state == "failed"


def test_each_step_gets_its_own_budget(store):
    seen = []

    def builder(o, s):
        class S:
            name = "a"

            def run(self, ctx):
                seen.append((ctx.budget.max_calls, ctx.budget.max_tokens, dict(o)))
                ctx.store.write_artifact("art_a", Dummy, {"x": 1})
                return StageResult(status="done", artifact="art_a")
        return S()

    Runner(store, Settings(), {"a": builder}, options={"a": {"max_calls": 7, "max_tokens": 900, "pause": 1}},
           pipeline=MINI[:1], make_model=lambda s, r: None, out=lambda m: None).run([MINI[0]])
    assert seen == [(7, 900, {"pause": 1})]  # les cles de budget ne vont pas au constructeur de l'etape


def test_builder_error_is_reported_as_failed_step(store):
    def bad(o, s):
        raise ValueError("chevauchement >= taille")

    r = Runner(store, Settings(), {"a": bad}, pipeline=MINI[:1], make_model=lambda s, r: None, out=lambda m: None)
    report = r.run([MINI[0]])
    assert report.exit_code == EXIT_FAILED and "chevauchement" in report.outcomes[0].message


def test_unexpected_bug_is_recorded_then_raised(store):
    def boom(o, s):
        raise RuntimeError("bug")

    r = Runner(store, Settings(), {"a": boom}, pipeline=MINI[:1], make_model=lambda s, r: None, out=lambda m: None)
    with pytest.raises(RuntimeError):
        r.run([MINI[0]])
    st = state_of(store).stages["a"]
    assert st.state == "failed" and "RuntimeError" in st.error


# -- entrees, reprise, adoption ----------------------------------------------------
def test_blocked_when_input_missing_with_only(setup, store):
    runner, calls, script, out = setup
    report = runner.run([MINI[1]])
    assert report.exit_code == EXIT_FAILED and calls == [] and "art_a" in report.outcomes[0].reason


def test_blocked_when_upstream_is_waiting_even_with_from(setup, store):
    runner, calls, script, out = setup
    script["b"] = "waiting"
    runner.run(list(MINI))
    calls.clear()
    report = runner.run([MINI[2]])  # --only c : b attend une decision
    assert report.exit_code == EXIT_FAILED and calls == [] and "waiting_human" in report.outcomes[0].reason


def test_adopts_existing_artifacts_without_state_file(setup, store):
    """Run lance a la main avec le CLI : pas de state.json, mais des artefacts. Rien n'est relance."""
    runner, calls, script, out = setup
    for name in ("art_a", "art_b", "art_c"):
        store.write_artifact(name, Dummy, {"x": 1})
    for name, age in (("art_a", -60), ("art_b", -50), ("art_c", -40)):
        set_mtime(store.artifact_path(name), age)
    assert not store.exists("state")
    report = runner.run(list(MINI))
    assert report.exit_code == EXIT_DONE and calls == []
    assert all(o.status == "skipped" for o in report.outcomes)
    assert {k: v.state for k, v in state_of(store).stages.items()} == {"a": "done", "b": "done", "c": "done"}


def test_adoption_with_open_gate_reruns_the_step(setup, store):
    runner, calls, script, out = setup
    for name, age in (("art_a", -60), ("art_b", -50)):
        store.write_artifact(name, Dummy, {"x": 1})
        set_mtime(store.artifact_path(name), age)
    runner.queue.open_item("G2", "thing", "b", "ancien")
    script["b"] = "waiting"
    report = runner.run(list(MINI)[:2])
    assert calls == ["b"] and report.exit_code == EXIT_WAITING


def test_corrupted_state_is_rebuilt(setup, store):
    runner, calls, script, out = setup
    store.artifact_path("state").write_text("{pas du json", encoding="utf-8")
    for name, age in (("art_a", -60), ("art_b", -50), ("art_c", -40)):
        store.write_artifact(name, Dummy, {"x": 1})
        set_mtime(store.artifact_path(name), age)
    report = runner.run(list(MINI))
    assert report.exit_code == EXIT_DONE and calls == [] and any("illisible" in m for m in out)


def test_interrupted_running_step_is_resumed(setup, store):
    runner, calls, script, out = setup
    store.write_artifact("state", RunState, {"run_id": "run_test", "stages": {"a": {"name": "a", "state": "running"}}})
    assert runner.run([MINI[0]]).exit_code == EXIT_DONE and calls == ["a"]


# -- mises a jour des entrees (fichiers modifies a la main) -------------------------
def test_done_step_is_rerun_when_hand_edited_file_is_newer(setup, store):
    runner, calls, script, out = setup
    runner.run(list(MINI))
    for name, age in (("art_a", -60), ("art_b", -50), ("art_c", -40)):
        set_mtime(store.artifact_path(name), age)
    (store.run_dir / "hand.json").write_text("[]", encoding="utf-8")  # ex. synthesis_exclusions.json modifie
    calls.clear()
    report = runner.run(list(MINI))
    assert calls == ["c"] and "hand.json" in report.outcomes[-1].reason


def test_upstream_rewrite_makes_downstream_stale(setup, store):
    runner, calls, script, out = setup
    runner.run(list(MINI))
    set_mtime(store.artifact_path("art_b"), -50)
    set_mtime(store.artifact_path("art_c"), -40)
    set_mtime(store.artifact_path("art_a"), -10)  # a refait plus tard que b
    set_mtime(store.artifact_path("art_b"), -50)
    calls.clear()
    runner.run(list(MINI))
    assert calls == ["b", "c"]


def test_small_date_differences_are_ignored(setup, store):
    runner, calls, script, out = setup
    for name in ("art_a", "art_b", "art_c"):
        store.write_artifact(name, Dummy, {"x": 1})
    set_mtime(store.artifact_path("art_c"), -30)
    set_mtime(store.artifact_path("art_b"), -29)  # 1 s d'ecart : copie de fichiers, pas une vraie modification
    set_mtime(store.artifact_path("art_a"), -31)
    assert runner.run(list(MINI)).exit_code == EXIT_DONE and calls == []


# -- avertissements ------------------------------------------------------------------
def test_orphan_open_item_is_a_warning_not_a_blocker(setup, store):
    runner, calls, script, out = setup
    runner.queue.open_item("G6", "synthesis", "vieux", "ancien texte")  # reste ouvert, jamais redemande
    report = runner.run(list(MINI))
    assert report.exit_code == EXIT_DONE
    assert any("G6:synthesis:vieux" in w for w in report.warnings)


def test_old_report_is_flagged_when_step_does_not_finish(setup, store):
    runner, calls, script, out = setup
    (store.run_dir / "report.md").write_text("ancien rapport", encoding="utf-8")
    script["c"] = "waiting"
    report = runner.run(list(MINI))
    assert report.exit_code == EXIT_WAITING
    assert any("report.md" in w and "version précédente" in w for w in report.warnings)


def test_rejected_gate_style_failure_is_not_looped(setup, store):
    """G6 rejete : l'etape renvoie `failed` ; le runner s'arrete, sans --force ni boucle."""
    runner, calls, script, out = setup
    script["c"] = "failed"
    report = runner.run(list(MINI))
    assert report.exit_code == EXIT_FAILED and calls == ["a", "b", "c"]
    assert [o.key for o in report.outcomes] == ["a", "b", "c"]


# -- apercu --------------------------------------------------------------------------
def test_dry_run_runs_nothing_and_explains(setup, store):
    runner, calls, script, out = setup
    report = runner.dry_run(list(MINI))
    assert calls == [] and report.exit_code == EXIT_DONE
    assert any("SERAIT LANCÉE" in m for m in out) and any("à examiner après" in m for m in out)
    assert not store.exists("state") and not store.exists("art_a")


def test_dry_run_reports_blocked_step(setup, store):
    runner, calls, script, out = setup
    report = runner.dry_run([MINI[1]])
    assert report.exit_code == EXIT_FAILED and any("BLOQUÉE" in m for m in out)


# -- trace -----------------------------------------------------------------------------
def test_trace_records_steps(setup, store):
    runner, calls, script, out = setup
    script["b"] = "waiting"
    runner.run(list(MINI))
    events = [(e["agent"], e["event"]) for e in runner.trace.read()]
    assert ("orchestrator", "step_started") in events and ("orchestrator", "run_stopped") in events
    finished = [e for e in runner.trace.read() if e["event"] == "step_finished"]
    assert [e["data"]["status"] for e in finished] == ["done", "waiting_human"]


def test_runner_stops_after_a_failure_even_if_next_step_is_independent(store):
    calls, script = [], {"a": "failed"}
    pipeline = (Step("a", "art_a"), Step("b", "art_b"))
    builders = {s.key: (lambda o, st, s=s: ScriptedStage(s.key, s.artifact, script, calls)) for s in pipeline}
    r = Runner(store, Settings(), builders, pipeline=pipeline, make_model=lambda s, r: None, out=lambda m: None)
    report = r.run(list(pipeline))
    assert report.exit_code == EXIT_FAILED and calls == ["a"]