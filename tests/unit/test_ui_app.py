"""Pages Streamlit avec `streamlit.testing.AppTest` : elles s'exécutent, affichent le bon état et ferment les points
via les contrôles partagés. Faux runs sur disque, aucun réseau, aucun LLM. Ignoré si Streamlit n'est pas installé."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from slrresearch.core.store import RunStore  # noqa: E402
from slrresearch.ui.overview import open_queue  # noqa: E402
from tests.download_stage_helpers import paper, setup_run  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "app"


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("SLR_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.chdir(tmp_path)  # pas de vrai .env ni de vraies options
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    return tmp_path / "runs"


def page(name, root, run="r1", reviewer="rahma"):
    at = AppTest.from_file(str(APP / name), default_timeout=30)
    at.session_state["current_run"] = run
    at.session_state["reviewer_name"] = reviewer
    return at.run()


def run_with_g2(root):
    store = RunStore(root, "r1")
    setup_run(store, [paper("A", abstract="Un résumé."), paper("B")], ["pending", "include"])
    open_queue(store).open_item("G2", "paper", "A", "désaccord entre A et B")
    return store


def test_home_without_any_run_asks_to_create_one(root):
    at = AppTest.from_file(str(APP / "Home.py"), default_timeout=30).run()
    assert not at.exception
    assert any("Choisissez ou créez un run" in w.value for w in at.warning)


def test_home_shows_stages_and_the_open_gate(root):
    run_with_g2(root)
    at = page("Home.py", root)
    assert not at.exception
    assert any("G2 (1)" in e.value for e in at.error)
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 13


def test_review_page_closes_a_point_with_the_gate_vocabulary_and_requires_a_justification(root):
    store = run_with_g2(root)
    at = page("pages/1_Revue.py", root)
    assert not at.exception
    assert [o.split(" :")[0] for o in at.radio[0].options] == ["include", "exclude"]
    submit = next(b for b in at.button if b.label == "Fermer ce point")
    submit.click().run()
    assert any("justification" in e.value.lower() for e in at.error)             # refusé : justification vide
    assert open_queue(store).get("G2:paper:A").status == "open"
    at.radio[0].set_value("include")
    at.text_area[0].set_value("pertinent pour la RQ1")
    next(b for b in at.button if b.label == "Fermer ce point").click().run()
    item = open_queue(store).get("G2:paper:A")
    assert item.status == "closed" and item.decision == "include" and item.decided_by == "rahma"
    assert any("Aucun point de revue ouvert" in s.value for s in at.success)


def test_review_page_without_reviewer_name_is_refused_by_the_shared_check(root):
    store = run_with_g2(root)
    at = page("pages/1_Revue.py", root, reviewer="")
    at.text_area[0].set_value("ok")
    next(b for b in at.button if b.label == "Fermer ce point").click().run()
    assert open_queue(store).get("G2:paper:A").status == "open"
    assert any("decided_by" in e.value for e in at.error)


def test_review_page_g3_offers_the_pdf_path_and_its_vocabulary(root):
    store = RunStore(root, "r1")
    setup_run(store, [paper("B")], ["include"])
    open_queue(store).open_item("G3", "paper", "B", "PDF à fournir")
    at = page("pages/1_Revue.py", root)
    assert not at.exception and [o.split(" :")[0] for o in at.radio[0].options] == ["provided", "unavailable"]
    assert any("manual" in m.value for m in at.markdown)
    at.text_area[0].set_value("fichier déposé")
    at.radio[0].set_value("provided")
    next(b for b in at.button if b.label == "Fermer ce point").click().run()
    assert any("aucun fichier" in e.value for e in at.error)                     # le contrôle PDF de close s'applique
    assert open_queue(store).get("G3:paper:B").status == "open"


def test_launch_page_preview_calls_nothing(root):
    RunStore(root, "r1")
    at = page("pages/2_Lancer.py", root)
    assert not at.exception
    at.text_input[0].set_value("LLM et revues")
    next(b for b in at.button if b.label.startswith("Aperçu")).click().run()
    assert not at.exception
    assert any("SERAIT LANCÉE" in c.value for c in at.code)
    assert not (root / "r1" / "artifacts" / "state.json").exists()


def test_report_page_shows_final_report_and_empty_states(root):
    store = RunStore(root, "r1")
    at = page("pages/3_Rapport.py", root)
    assert not at.exception and any("Pas de report.md" in i.value for i in at.info)
    (store.run_dir / "report.md").write_text("# Synthèse : test\n\nTexte.", encoding="utf-8")
    at = page("pages/3_Rapport.py", root)
    assert not at.exception and any("Synthèse : test" in m.value for m in at.markdown)


def test_launch_without_topic_is_refused_in_plain_french(root):
    import sys
    sys.path.insert(0, str(APP))
    import common

    RunStore(root, "r1")
    at = page("pages/2_Lancer.py", root)
    next(b for b in at.button if b.label == "Lancer / reprendre").click().run()
    assert not at.exception
    assert any("Indiquez le sujet" in e.value for e in at.error)
    assert not common.get_launcher(str(root)).is_running()


def _page_with_job(root, **job):
    import sys
    sys.path.insert(0, str(APP))
    import common
    from slrresearch.ui.launcher import JobStatus

    RunStore(root, "r1")
    common.get_launcher(str(root))._job = JobStatus(run_id="r1", **job)
    return page("pages/2_Lancer.py", root)


def test_failure_messages_have_no_terminal_wording_and_unexpected_offers_retry(root):
    from slrresearch.ui.failures import classify

    failure = classify("boom", unexpected=True)
    at = _page_with_job(root, exit_code=1, failure=failure, lines=["ÉCHEC : boom"])
    assert not at.exception
    assert any("Une erreur inattendue s'est produite" in e.value for e in at.error)
    assert any(b.label == "Réessayer" for b in at.button)
    shown = " ".join([e.value for e in at.error] + [w.value for w in at.warning])
    assert "cli.py" not in shown and "terminal" not in shown.lower() and "corrigez" not in shown.lower()


def test_config_failure_has_no_retry_and_waiting_shows_countdown(root):
    import time
    from slrresearch.ui.failures import classify

    at = _page_with_job(root, exit_code=1, failure=classify("Configurez le modèle juge dans .env."))
    assert any("Configuration du serveur incomplète" in e.value for e in at.error)
    assert not any(b.label == "Réessayer" for b in at.button)
    rate = classify("Limite de débit", [{"event": "llm_error", "data": {"error": "try again in 1m40s", "retry_suppressed": True}}])
    at = _page_with_job(root, running=True, resumes=1, failure=rate, waiting_until=time.time() + 100)
    assert any("En pause" in w.value and "reprise dans 1 min" in w.value for w in at.warning)
    assert any(b.label == "Arrêter après l'étape en cours" for b in at.button)


def test_review_page_bulk_close_needs_confirmation_then_closes_all_points_of_the_gate(root):
    store = run_with_g2(root)
    open_queue(store).open_item("G2", "paper", "B", "autre désaccord")
    at = page("pages/1_Revue.py", root)
    assert not at.exception
    assert not any(b.label.startswith("Fermer les") for b in at.button)          # pas de bouton groupé pour « Toutes »
    at.selectbox[0].set_value("G2").run()
    bulk = next(b for b in at.button if b.label == "Fermer les 2 points")
    at.text_area(key="bw_G2").set_value("tous pertinents")
    bulk.click().run()
    assert any("Cochez la confirmation" in e.value for e in at.error)
    assert open_queue(store).get("G2:paper:A").status == "open"
    at.checkbox(key="bc_G2").check()
    next(b for b in at.button if b.label == "Fermer les 2 points").click().run()
    assert not at.exception
    for pid in ("A", "B"):
        item = open_queue(store).get(f"G2:paper:{pid}")
        assert item.status == "closed" and item.decision == "include" and "décision groupée" in item.justification
    assert any("2 point(s) de G2 fermé(s)" in s.value for s in at.success)


def test_review_page_multi_select_closes_only_the_checked_points(root):
    store = run_with_g2(root)
    open_queue(store).open_item("G2", "paper", "B", "autre désaccord")
    open_queue(store).open_item("G2", "paper", "C", "troisième")
    at = page("pages/1_Revue.py", root)
    assert not any(b.label.startswith("Appliquer à") for b in at.button)         # pas de sélection pour « Toutes »
    at.selectbox[0].set_value("G2").run()
    apply = next(b for b in at.button if b.label.startswith("Appliquer à"))
    assert apply.disabled and apply.label == "Appliquer à 0 point(s) sélectionné(s)"
    at.checkbox(key="sel_G2:paper:A").check()
    at.checkbox(key="sel_G2:paper:C").check().run()
    at.radio(key="sd_G2").set_value("exclude")
    next(b for b in at.button if b.label.startswith("Appliquer à")).click().run()
    assert any("justification" in e.value.lower() for e in at.error)             # justification obligatoire
    at.text_area(key="sw_G2").set_value("hors sujet")
    next(b for b in at.button if b.label == "Appliquer à 2 point(s) sélectionné(s)").click().run()
    assert not at.exception
    assert open_queue(store).get("G2:paper:A").decision == "exclude"
    assert open_queue(store).get("G2:paper:C").decision == "exclude"
    assert open_queue(store).get("G2:paper:B").status == "open"
    assert any("2 point(s) de G2 fermé(s)" in s.value for s in at.success)


def test_review_page_select_all_button_checks_every_point(root):
    store = run_with_g2(root)
    open_queue(store).open_item("G2", "paper", "B", "autre désaccord")
    at = page("pages/1_Revue.py", root)
    at.selectbox[0].set_value("G2").run()
    next(b for b in at.button if b.label == "Tout sélectionner").click().run()
    assert all(at.checkbox(key=f"sel_G2:paper:{p}").value for p in "AB")
    assert any(b.label == "Appliquer à 2 point(s) sélectionné(s)" for b in at.button)


def test_close_and_resume_only_relaunches_when_nothing_else_is_open(root):
    import sys
    sys.path.insert(0, str(APP))
    import common

    store = run_with_g2(root)
    open_queue(store).open_item("G2", "paper", "B", "autre désaccord")
    launched = []
    common.get_launcher(str(root)).start = lambda run_id, *a: launched.append(run_id)
    at = page("pages/1_Revue.py", root)
    at.text_area(key="w_G2:paper:A").set_value("ok")
    at.checkbox(key="r_G2:paper:A").check()
    next(b for b in at.button if b.label == "Fermer ce point").click().run()
    assert launched == [] and any("il reste 1 point(s) ouvert(s)" in i.value for i in at.info)   # B est encore ouvert
    at = page("pages/1_Revue.py", root)
    at.text_area(key="w_G2:paper:B").set_value("ok")
    at.checkbox(key="r_G2:paper:B").check()
    next(b for b in at.button if b.label == "Fermer ce point").click().run()
    assert launched == ["r1"] and any("a été relancé" in i.value for i in at.info)


def test_settings_page_saves_only_changes_then_resets(root):
    from slrresearch.ui.run_settings import load_overrides

    store = RunStore(root, "r1")
    at = page("pages/4_Reglages.py", root)
    assert not at.exception
    assert at.number_input(key="rs_search_results_per_query").value == 50
    at.number_input(key="rs_search_results_per_query").set_value(30)
    next(b for b in at.button if b.label == "Enregistrer les réglages").click().run()
    assert not at.exception and load_overrides(store) == {("search", "results_per_query"): 30}
    assert any("50 → 30" in s.value for s in at.success)
    at = page("pages/4_Reglages.py", root)
    assert at.number_input(key="rs_search_results_per_query").value == 30
    next(b for b in at.button if b.label == "Rétablir les valeurs par défaut").click().run()
    assert load_overrides(store) == {} and any("rétablies" in s.value for s in at.success)


def test_settings_page_shows_server_config_without_keys(root, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "SECRET-VALUE")
    monkeypatch.setenv("GROQ_MODEL_JUDGE", "autre-modele")
    RunStore(root, "r1")
    at = page("pages/4_Reglages.py", root)
    assert not at.exception
    rows = at.dataframe[-1].value
    assert list(rows["Clé"]) == ["présente"] * 5 and "SECRET-VALUE" not in rows.to_csv()
    assert any("autre modèle que l'extracteur" in s.value for s in at.success)


def test_launch_page_shows_collapsed_llm_errors(root):
    import json
    store = RunStore(root, "r1")
    at = page("pages/2_Lancer.py", root)
    assert not at.exception and any("Aucune erreur LLM" in c.value for c in at.caption)
    store.trace_path.write_text(json.dumps({"ts": "t1", "agent": "llm", "event": "llm_error", "data": {"error": "429 trop vite"}}) + "\n",
                                encoding="utf-8")
    at = page("pages/2_Lancer.py", root)
    assert any("429 trop vite" in c.value for c in at.code)