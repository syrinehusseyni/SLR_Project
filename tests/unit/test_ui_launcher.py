"""Lanceur de l'interface : MÊME Runner que le CLI, en arrière-plan. Faux stages, aucun réseau."""
import threading

import pytest
from pydantic import BaseModel

from slrresearch.core.config import Settings
from slrresearch.core.contract import StageResult
from slrresearch.core.errors import ConfigError
from slrresearch.core.schemas.run import RunState
from slrresearch.core.store import RunStore
from slrresearch.orchestrator.pipeline import Step
from slrresearch.ui.launcher import LaunchRefused, RunLauncher

MINI = (
    Step("a", "art_a"),
    Step("b", "art_b", requires=("art_a",), gates=("G2",)),
)


class Dummy(BaseModel):
    x: int = 1


class Stage:
    def __init__(self, key, artifact, behaviour, calls, gate=None, gate_event=None):
        self.name, self.artifact, self.behaviour, self.calls, self.gate, self.event = key, artifact, behaviour, calls, gate, gate_event

    def run(self, ctx):
        self.calls.append(self.name)
        if self.event is not None:
            self.event.wait(5)
        if self.behaviour == "boom":
            raise RuntimeError("bug simulé")
        ctx.store.write_artifact(self.artifact, Dummy, {"x": 1})
        if self.behaviour == "waiting":
            item = ctx.queue.open_item(self.gate, "thing", self.name, "à relire")
            return StageResult(status="waiting_human", artifact=self.artifact, review_items=[item])
        return StageResult(status="done", artifact=self.artifact)


def make(tmp_path, behaviours=None, event=None, topics=None):
    calls, behaviours = [], behaviours or {}
    seen_options = {}

    def builders_factory(progress=None):
        gates = {"a": None, "b": "G2"}
        return {s.key: (lambda o, st, s=s: Stage(s.key, s.artifact, behaviours.get(s.key, "done"), calls, gates[s.key],
                                                  event if s.key == "a" else None)) for s in MINI}

    def options_loader(path):
        opts = {"questions": {}, "a": {}, "b": {}}
        seen_options["path"] = path
        if topics is not None:
            topics.append(opts)
        return opts

    launcher = RunLauncher(tmp_path, options_path="x.yaml", settings_loader=Settings, builders_factory=builders_factory,
                           options_loader=options_loader, make_model=lambda s, r: None, pipeline=MINI)
    return launcher, calls, seen_options


def test_start_runs_in_background_and_reports_done(tmp_path):
    launcher, calls, seen = make(tmp_path)
    launcher.start("r1")
    launcher.wait(5)
    st = launcher.status()
    assert not st.running and st.exit_code == 0
    assert calls == ["a", "b"] and any("Terminé" in l for l in st.lines)
    assert seen["path"] == "x.yaml"
    state = RunStore(tmp_path, "r1").read_artifact("state", RunState)
    assert state.stages["a"].state == "done"


def test_stops_at_a_gate_with_exit_code_2(tmp_path):
    launcher, calls, _ = make(tmp_path, {"b": "waiting"})
    launcher.start("r1"); launcher.wait(5)
    st = launcher.status()
    assert st.exit_code == 2 and any("G2:thing:b" in l for l in st.lines)


def test_second_start_is_refused_while_a_run_is_in_progress(tmp_path):
    event = threading.Event()
    launcher, calls, _ = make(tmp_path, event=event)
    launcher.start("r1")
    assert launcher.is_running() and launcher.status().running
    with pytest.raises(LaunchRefused, match="déjà en cours"):
        launcher.start("r2")
    event.set(); launcher.wait(5)
    assert not launcher.is_running() and launcher.status().exit_code == 0
    launcher.start("r2"); launcher.wait(5)       # de nouveau possible
    assert launcher.status().run_id == "r2"


def test_unexpected_bug_is_reported_and_unlocks_the_launcher(tmp_path):
    launcher, calls, _ = make(tmp_path, {"a": "boom"})
    launcher.start("r1"); launcher.wait(5)
    st = launcher.status()
    assert st.exit_code == 1 and "bug simulé" in st.error and not st.running
    assert RunStore(tmp_path, "r1").read_artifact("state", RunState).stages["a"].state == "failed"
    launcher.start("r1"); launcher.wait(5)       # pas de verrou coincé


def test_preview_calls_no_stage_and_writes_no_state(tmp_path):
    launcher, calls, _ = make(tmp_path)
    lines, code = launcher.preview("r1")
    assert calls == [] and code == 0 and any("SERAIT LANCÉE" in l for l in lines) and any("aucun appel LLM" in l for l in lines)
    assert not (tmp_path / "r1" / "artifacts" / "state.json").exists()


def test_from_until_and_invalid_steps(tmp_path):
    launcher, calls, _ = make(tmp_path)
    launcher.start("r1", until_step="a"); launcher.wait(5)
    assert calls == ["a"]
    with pytest.raises(LaunchRefused, match="etape inconnue"):
        launcher.start("r1", from_step="nope")
    with pytest.raises(LaunchRefused, match="apres"):
        launcher.preview("r1", from_step="b", until_step="a")
    assert not launcher.is_running()


def test_invalid_run_id_and_config_errors_are_refused_before_any_thread(tmp_path):
    launcher, calls, _ = make(tmp_path)
    with pytest.raises(LaunchRefused):
        launcher.start("../evil")

    def broken():
        raise ConfigError("LLM_PROVIDER inconnu")
    launcher.settings_loader = broken
    with pytest.raises(ConfigError, match="LLM_PROVIDER"):
        launcher.start("r1")
    assert not launcher.is_running() and calls == []


def test_topic_is_passed_to_the_questions_options(tmp_path):
    seen = []
    launcher, _, _ = make(tmp_path, topics=seen)
    launcher.start("r1", topic="LLM et revues"); launcher.wait(5)
    assert seen[0]["questions"]["topic"] == "LLM et revues"