"""Tableau de bord : où en est le run, quelles décisions humaines attendent, que ferait « Lancer »."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from common import get_launcher, require_run, runs_root  # noqa: E402
from slrresearch.ui.overview import run_overview  # noqa: E402

st.set_page_config(page_title="SLRResearchAI", page_icon="📚", layout="wide")
store, reviewer = require_run()

st.title("SLRResearchAI : tableau de bord")
view = run_overview(store)
st.subheader(f"Run « {view.run_id} »" + (f" : {view.topic}" if view.topic else ""))

if get_launcher(str(runs_root())).is_running():
    st.info("Un lancement est en cours (page « Lancer »). Les états ci-dessous peuvent changer.")
for warning in view.warnings:
    st.warning(warning)

by_gate = view.open_by_gate()
if by_gate:
    st.error("Décision humaine requise : " + ", ".join(f"{g} ({n})" for g, n in sorted(by_gate.items())))
    st.page_link("pages/1_Revue.py", label="Ouvrir la file de revue", icon="📝")
elif view.finished:
    st.success("Toutes les étapes sont terminées.")
else:
    st.page_link("pages/2_Lancer.py", label="Lancer ou reprendre le pipeline", icon="▶️")

st.dataframe(
    [{"Étape": s.label, "État": s.state_label, "Points ouverts": s.open_items, "Prochain lancement": s.next_action,
      "Erreur": s.error} for s in view.stages],
    hide_index=True, height=490)

c1, c2 = st.columns(2)
c1.metric("Rapport final (report.md)", "présent" if view.report_final else "absent")
c2.metric("Brouillon (report_draft.md)", "présent" if view.report_draft else "absent")
if view.report_final or view.report_draft:
    st.page_link("pages/3_Rapport.py", label="Voir le rapport", icon="📄")
st.caption("L'outil produit une revue ASSISTÉE : un statut « vérifié » veut dire « la citation existe et soutient la phrase », "
           "pas « la conclusion est vraie ».")