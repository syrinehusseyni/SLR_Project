"""Lancer ou reprendre le pipeline (même runner que la ligne de commande), avec aperçu sans appel."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from common import get_launcher, require_run, runs_root  # noqa: E402
from slrresearch.core.errors import SLRError  # noqa: E402
from slrresearch.orchestrator.pipeline import PIPELINE  # noqa: E402
from slrresearch.ui.failures import format_wait, llm_error_lines  # noqa: E402
from slrresearch.ui.overview import run_overview  # noqa: E402
import time  # noqa: E402

EXIT_TEXT = {0: ("success", "Terminé : toutes les étapes demandées sont faites."),
             130: ("warning", "Arrêté à votre demande. Vous pouvez reprendre quand vous voulez.")}

st.set_page_config(page_title="Lancer · SLRResearchAI", page_icon="▶️", layout="wide")
store, reviewer = require_run()
launcher = get_launcher(str(runs_root()))
view = run_overview(store)

st.title("Lancer ou reprendre")
st.caption("Le pipeline s'arrête aux décisions humaines ; les étapes déjà faites sont ignorées. "
           "En cas de limite du fournisseur ou d'erreur passagère, l'application attend et reprend toute seule "
           "(5 reprises au plus, environ 1 heure d'attente au plus).")

keys = [s.key for s in PIPELINE]
topic = ""
if view.stages[0].state != "done":
    topic = st.text_input("Sujet de la revue (obligatoire pour l'étape « questions »)", value=view.topic).strip()
c1, c2 = st.columns(2)
from_step = c1.selectbox("De l'étape", keys, index=0)
until_step = c2.selectbox("Jusqu'à l'étape", keys, index=len(keys) - 1)

b1, b2 = st.columns(2)
if b1.button("Aperçu (aucun appel LLM ni réseau)"):
    try:
        lines, _ = launcher.preview(store.run_id, from_step, until_step, topic)
        st.code("\n".join(lines))
    except SLRError as exc:
        st.error(str(exc))
if b2.button("Lancer / reprendre", type="primary", disabled=launcher.is_running()):
    if view.stages[0].state != "done" and not topic:
        st.error("Indiquez le sujet de la revue avant de lancer.")
    else:
        try:
            launcher.start(store.run_id, from_step, until_step, topic)
            st.session_state["last_launch"] = (from_step, until_step, topic)
            st.session_state["watch_job"] = True
        except SLRError as exc:
            st.error(str(exc))


def show_failure(status) -> None:
    failure = status.failure
    if failure is None:
        return
    if status.running and status.waiting_until:
        remaining = max(0.0, status.waiting_until - time.time())
        st.warning(f"En pause : {failure.title.lower()}, reprise dans {format_wait(remaining)} "
                   f"(reprise automatique {status.resumes}/5).")
        return
    if status.running:
        return
    kind = st.warning if failure.category == "human" else st.error
    kind(f"{failure.title}. {failure.advice}")
    if failure.button == "review":
        st.page_link("pages/1_Revue.py", label="Aller à la Revue", icon="📝")
    if failure.button == "settings":
        st.page_link("pages/4_Reglages.py", label="Aller aux Réglages", icon="⚙️")
    if failure.button == "report":
        st.page_link("pages/3_Rapport.py", label="Aller au Rapport", icon="📄")
    if failure.button == "retry" and st.button("Réessayer", type="primary", key="retry_job"):
        last = st.session_state.get("last_launch", (None, None, ""))
        try:
            launcher.start(status.run_id, *last)
            st.session_state["watch_job"] = True
            st.rerun()
        except SLRError as exc:
            st.error(str(exc))
    if failure.technical:
        with st.expander("Détails techniques"):
            st.code(failure.technical)


def show_job() -> None:
    status = launcher.status()
    if not status.run_id:
        st.info("Aucun lancement depuis le démarrage de l'application.")
        return
    if status.running:
        if status.stopping:
            st.info("Arrêt demandé : l'étape en cours se termine, puis le pipeline s'arrête.")
        else:
            st.info(f"Lancement en cours (run « {status.run_id} »). Vous pouvez quitter cette page : le travail continue.")
            if st.button("Arrêter après l'étape en cours", key="stop_job"):
                launcher.request_stop()
    elif status.exit_code in EXIT_TEXT:
        kind, text = EXIT_TEXT[status.exit_code]
        getattr(st, kind)(f"Run « {status.run_id} » : {text}")
    elif status.exit_code == 2 and status.failure is None:
        st.warning("Une décision humaine est nécessaire.")
    show_failure(status)
    with st.expander("Journal détaillé"):
        st.code("\n".join(status.lines[-200:]) or "(aucune sortie)")
    if not status.running and st.session_state.pop("watch_job", False):
        st.rerun()  # fin du lancement : rafraîchir toute la page (tableau des étapes)


st.subheader("Dernier lancement")
st.fragment(run_every="2s" if launcher.is_running() else None)(show_job)()

with st.expander("Dernières erreurs LLM"):
    errors = llm_error_lines(store.trace_path)
    if errors:
        st.code("\n".join(errors))
    else:
        st.caption("Aucune erreur LLM enregistrée pour ce run.")

st.subheader("État des étapes")
st.dataframe([{"Étape": s.label, "État": s.state_label, "Prochain lancement": s.next_action} for s in view.stages],
             hide_index=True, height=490)