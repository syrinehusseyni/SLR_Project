"""Rapport final, brouillon G6 et retrait de phrases (synthesis_exclusions.json) : jamais de réécriture, jamais d'ajout."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from common import get_launcher, require_run, runs_root  # noqa: E402
from slrresearch.core.errors import SLRError  # noqa: E402
from slrresearch.ui.exclusions import add_exclusion, list_exclusions, remove_exclusion, verified_sentences  # noqa: E402
from slrresearch.ui.launcher import LaunchRefused  # noqa: E402
from slrresearch.ui.overview import run_overview  # noqa: E402

st.set_page_config(page_title="Rapport · SLRResearchAI", page_icon="📄", layout="wide")
store, reviewer = require_run()
launcher = get_launcher(str(runs_root()))
view = run_overview(store)

st.title("Rapport")
for warning in view.warnings:
    st.warning(warning)


def read(name: str) -> str | None:
    path = store.run_dir / name
    return path.read_text(encoding="utf-8") if path.exists() else None


final, draft = read("report.md"), read("report_draft.md")
tab_final, tab_draft, tab_removed = st.tabs(["Rapport final", "Brouillon (G6)", "Phrases retirées"])

with tab_final:
    if final is None:
        st.info("Pas de report.md : il n'est écrit qu'après l'approbation de la porte G6.")
    else:
        st.download_button("Télécharger report.md", final, file_name=f"{store.run_id}_report.md", mime="text/markdown")
        st.markdown(final)

with tab_draft:
    if draft is None:
        st.info("Pas de brouillon : l'étape « synthesis » n'a pas encore écrit report_draft.md.")
    else:
        st.caption("Contrôlez chaque phrase contre sa citation : « vérifiée » ne veut pas dire « vraie ».")
        st.markdown(draft)

with tab_removed:
    st.write("Retirer une phrase du texte : elle est conservée dans l'artefact avec sa raison, jamais réécrite. "
             "Relancez ensuite la synthèse : un nouveau point G6 s'ouvre sur le nouveau texte (aucun appel LLM si rien d'autre ne change).")
    try:
        entries = list_exclusions(store.run_dir)
    except ValueError as exc:
        st.error(str(exc))
        entries = []
    for index, entry in enumerate(entries):
        c1, c2 = st.columns([6, 1])
        c1.markdown(f"> {entry['phrase']}\n\n*{entry['raison']}* ({entry['par']})")
        if c2.button("Rétablir", key=f"del_{index}"):
            try:
                remove_exclusion(store.run_dir, index)
            except (ValueError, SLRError) as exc:
                st.error(str(exc))
            else:
                st.rerun()
    sentences = verified_sentences(store)
    if not sentences:
        st.info("Aucune phrase vérifiée à retirer (la synthèse n'est pas écrite).")
    else:
        with st.form("add_exclusion", clear_on_submit=True):
            pick = st.selectbox("Phrase à retirer", range(len(sentences)),
                                format_func=lambda i: f"{sentences[i].rq_id} · {sentences[i].theme[:40]} : {sentences[i].text[:110]}")
            reason = st.text_input("Raison (obligatoire)")
            if st.form_submit_button("Retirer cette phrase"):
                if not reviewer:
                    st.error("Saisissez votre nom dans la barre latérale.")
                else:
                    try:
                        add_exclusion(store.run_dir, sentences[pick].text, reason, reviewer)
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        st.rerun()
    if entries and st.button("Relancer la synthèse maintenant", disabled=launcher.is_running()):
        try:
            launcher.start(store.run_id, "synthesis", "synthesis")
            st.session_state["watch_job"] = True
            st.success("Synthèse relancée : suivez-la dans la page « Lancer ».")
        except (LaunchRefused, SLRError) as exc:
            st.error(str(exc))