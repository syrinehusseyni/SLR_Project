"""Phase 2 (sans Streamlit) : réglages par run, configuration en lecture seule, sélection multiple, reprise après fermeture,
dernières erreurs LLM. Aucun réseau, aucun LLM."""
import json

import pytest

from slrresearch.core.config import Settings
from slrresearch.core.errors import ReviewError
from slrresearch.core.store import RunStore
from slrresearch.ui.failures import llm_error_lines
from slrresearch.ui.launcher import LaunchRefused, RunLauncher
from slrresearch.ui.overview import open_queue
from slrresearch.ui.review import close_selected_items, resume_after_close
from slrresearch.ui.run_settings import (FILE_NAME, SettingsError, apply_overrides, field_for, load_overrides,
                                         reset_overrides, update_overrides, validate_value)
from slrresearch.ui.server_config import describe
from tests.download_stage_helpers import paper, setup_run


# ---------------------------------------------------------------- réglages
def test_validate_value_types_and_bounds():
    f = field_for("search", "results_per_query")
    assert validate_value(f, "30") == 30 and validate_value(f, 30.0) == 30
    for bad in (4, 201, "abc", 2.5, None, True):
        with pytest.raises(SettingsError):
            validate_value(f, bad)
    assert validate_value(field_for("screening", "min_confidence"), 0.5) == 0.5
    with pytest.raises(SettingsError):
        validate_value(field_for("screening", "min_confidence"), 1.5)


def test_only_changed_values_are_saved_and_reset_removes_the_file(tmp_path):
    store = RunStore(tmp_path, "r")
    shown = {("search", "results_per_query"): 50, ("studycards", "top_k"): 5}
    changes = update_overrides(store, {("search", "results_per_query"): 30, ("studycards", "top_k"): 5}, shown)
    assert len(changes) == 1 and "50 → 30" in changes[0]
    assert load_overrides(store) == {("search", "results_per_query"): 30}
    assert json.loads((store.run_dir / FILE_NAME).read_text())["options"] == {"search": {"results_per_query": 30}}
    assert update_overrides(store, {("search", "results_per_query"): 30}, {("search", "results_per_query"): 30}) == []
    assert load_overrides(store) == {("search", "results_per_query"): 30}      # un réglage inchangé reste en place
    reset_overrides(store)
    assert load_overrides(store) == {} and not (store.run_dir / FILE_NAME).exists()


def test_invalid_value_writes_nothing(tmp_path):
    store = RunStore(tmp_path, "r")
    with pytest.raises(SettingsError):
        update_overrides(store, {("search", "results_per_query"): 30, ("studycards", "top_k"): 999},
                         {("search", "results_per_query"): 50, ("studycards", "top_k"): 5})
    assert not (store.run_dir / FILE_NAME).exists()
    with pytest.raises(SettingsError):
        update_overrides(store, {("search", "inconnu"): 1}, {("search", "inconnu"): 2})


def test_corrupted_or_unknown_settings(tmp_path):
    store = RunStore(tmp_path, "r")
    (store.run_dir / FILE_NAME).write_text("{pas du json", encoding="utf-8")
    with pytest.raises(SettingsError, match="rétablissez"):
        load_overrides(store)
    (store.run_dir / FILE_NAME).write_text(json.dumps({"options": {"search": {"results_per_query": 20, "evil": 1},
                                                                   "inconnue": {"x": 1}}}), encoding="utf-8")
    assert load_overrides(store) == {("search", "results_per_query"): 20}       # l'inconnu n'atteint jamais le Runner
    (store.run_dir / FILE_NAME).write_text(json.dumps({"options": {"search": {"results_per_query": 9999}}}), encoding="utf-8")
    with pytest.raises(SettingsError):
        load_overrides(store)


def test_apply_overrides_only_touches_existing_steps():
    options = {"search": {"results_per_query": 50}}
    applied = apply_overrides(options, {("search", "results_per_query"): 20, ("studycards", "top_k"): 3})
    assert options == {"search": {"results_per_query": 20}} and applied == {("search", "results_per_query")}


def test_launcher_uses_run_settings_and_does_not_recompute_a_manual_budget(tmp_path):
    store = RunStore(tmp_path, "r1")
    (store.artifacts_dir / "extraction.json").write_text(json.dumps({"papers": [{}] * 10}))
    (store.artifacts_dir / "facet_plan.json").write_text(json.dumps({"facets": [{}] * 8}))
    seen = []

    def loader(path):
        opts = {"questions": {}, "search": {"results_per_query": 50}, "facet-evidence": {"max_calls": 100}}
        seen.append(opts)
        return opts

    launcher = RunLauncher(tmp_path, options_path="x", settings_loader=Settings, builders_factory=lambda progress=None: {},
                           options_loader=loader, make_model=lambda s, r: None)
    launcher._runner("r1", "", lambda line: None)
    assert seen[-1]["facet-evidence"]["max_calls"] == 228 and seen[-1]["search"]["results_per_query"] == 50
    update_overrides(store, {("search", "results_per_query"): 20, ("facet-evidence", "max_calls"): 150},
                     {("search", "results_per_query"): 50, ("facet-evidence", "max_calls"): 228})
    launcher._runner("r1", "", lambda line: None)
    assert seen[-1]["search"]["results_per_query"] == 20 and seen[-1]["facet-evidence"]["max_calls"] == 150


# ---------------------------------------------------------------- configuration en lecture seule
def test_server_config_never_exposes_a_key():
    settings = Settings(llm_provider="groq", groq_api_key="SECRET-KEY", groq_model="m1",
                        role_models={"judge": "m2"})
    view = describe(settings)
    assert {r.role: r.model for r in view.roles}["judge"] == "m2" and view.judge_independent
    assert all(r.key_present is True for r in view.roles)
    assert "SECRET-KEY" not in repr(view)
    assert describe(Settings(llm_provider="groq")).roles[0].key_present is False
    assert describe(Settings(llm_provider="ollama")).roles[0].key_present is None
    assert not describe(Settings(llm_provider="ollama")).judge_independent


# ---------------------------------------------------------------- dernières erreurs LLM
def test_llm_error_lines_reads_the_tail_and_ignores_garbage(tmp_path):
    path = tmp_path / "trace.jsonl"
    assert llm_error_lines(path) == []
    lines = [json.dumps({"ts": f"t{i}", "agent": "llm", "event": "llm_error", "data": {"error": f"E{i}"}}) for i in range(12)]
    lines.insert(3, "{cassé \"llm_error\"")
    lines.insert(4, json.dumps({"ts": "x", "agent": "a", "event": "autre", "data": {}}))
    path.write_text("\n".join(lines), encoding="utf-8")
    out = llm_error_lines(path, limit=3)
    assert out == ["t9 E9", "t10 E10", "t11 E11"]


# ---------------------------------------------------------------- sélection multiple et reprise
def three_g2(tmp_path):
    store = RunStore(tmp_path, "r1")
    setup_run(store, [paper("A"), paper("B"), paper("C")], ["pending", "pending", "pending"])
    queue = open_queue(store)
    for pid in "ABC":
        queue.open_item("G2", "paper", pid, f"désaccord {pid}")
    return store, queue


def test_close_selected_items_closes_only_the_chosen_ones(tmp_path):
    store, queue = three_g2(tmp_path)
    result = close_selected_items(store, queue, "G2", ["G2:paper:A", "G2:paper:C"], "exclude", "rahma", "hors sujet")
    assert result.closed == ["G2:paper:A", "G2:paper:C"] and result.failed == []
    assert queue.get("G2:paper:B").status == "open"
    item = queue.get("G2:paper:A")
    assert item.decision == "exclude" and "décision groupée : 2 points G2" in item.justification and item.decided_by == "rahma"


def test_close_selected_items_controls(tmp_path):
    store, queue = three_g2(tmp_path)
    with pytest.raises(ReviewError):
        close_selected_items(store, queue, "G2", [], "include", "rahma", "ok")
    with pytest.raises(ReviewError):
        close_selected_items(store, queue, "G2", ["G2:paper:A"], "include", "rahma", " ")
    with pytest.raises(ReviewError):
        close_selected_items(store, queue, "G2", ["G2:paper:A"], "include", "", "ok")
    result = close_selected_items(store, queue, "G2", ["G2:paper:A", "G9:paper:Z", "G2:paper:B"], "approved", "rahma", "ok")
    assert result.closed == [] and len(result.failed) == 3          # « approved » n'est pas dans le vocabulaire de G2
    assert all(queue.get(f"G2:paper:{p}").status == "open" for p in "ABC")
    result = close_selected_items(store, queue, "G2", ["G2:paper:A", "G2:paper:A"], "include", "rahma", "ok")
    assert result.closed == ["G2:paper:A"] and len(result.failed) == 1  # un point déjà fermé n'est jamais refermé


class FakeLauncher:
    def __init__(self, refuse=None):
        self.started, self.refuse = [], refuse

    def start(self, run_id, *args):
        if self.refuse:
            raise LaunchRefused(self.refuse)
        self.started.append(run_id)


def test_resume_after_close_only_when_nothing_is_open(tmp_path):
    store, queue = three_g2(tmp_path)
    fake = FakeLauncher()
    message = resume_after_close(fake, store, queue)
    assert "n'est pas relancé" in message and "3 point(s)" in message and fake.started == []
    close_selected_items(store, queue, "G2", ["G2:paper:A", "G2:paper:B", "G2:paper:C"], "include", "rahma", "ok")
    assert "relancé" in resume_after_close(fake, store, queue) and fake.started == ["r1"]
    message = resume_after_close(FakeLauncher(refuse="un lancement est déjà en cours"), store, queue)
    assert "déjà en cours" in message and "cli.py" not in message