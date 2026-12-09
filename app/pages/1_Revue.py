"""File de revue humaine (portes G1 à G6). La fermeture passe par hitl.validation, les mêmes contrôles que la ligne de commande."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from common import get_launcher, require_run, runs_root  # noqa: E402
from slrresearch.core.errors import SLRError  # noqa: E402
from slrresearch.hitl.validation import allowed_decisions, close_review_item  # noqa: E402
from slrresearch.ui.overview import open_queue  # noqa: E402
from slrresearch.ui.protocol_edit import GATE_ITEM, apply_protocol_edits, read_protocol  # noqa: E402
from slrresearch.ui.review import (close_gate_items, close_selected_items, deposit_pdf, item_context,  # noqa: E402
                                   resume_after_close)

MAX_SHOWN = 25
MAX_SELECT = 200
GATE_TITLES = {"G1": "G1 · Protocole", "G2": "G2 · Screening", "G3": "G3 · PDF à fournir", "G4": "G4 · Qualité",
               "G5": "G5 · Preuves", "G6": "G6 · Relecture de la synthèse"}
DECISION_HELP = {"approved": "approuver", "rejected": "refuser", "include": "inclure l'étude", "exclude": "exclure l'étude",
                 "provided": "PDF déposé", "unavailable": "PDF introuvable"}

st.set_page_config(page_title="Revue · SLRResearchAI", page_icon="📝", layout="wide")
store, reviewer = require_run()
queue = open_queue(store)
launcher = get_launcher(str(runs_root()))

st.title("File de revue humaine")
if launcher.is_running():
    st.warning("Un lancement est en cours : vos décisions seront prises en compte à sa prochaine reprise.")
if not reviewer:
    st.warning("Saisissez votre nom dans la barre latérale avant de fermer un point (il est enregistré avec la décision).")

flash = st.session_state.pop("protocol_flash", None)
if flash:
    st.success(flash)
bulk_flash = st.session_state.pop("bulk_flash", None)
if bulk_flash:
    if bulk_flash["ok"]:
        st.success(bulk_flash["ok"])
    for point, reason in bulk_flash["failed"]:
        st.error(f"{point} : {reason} (le point reste ouvert)")
    if bulk_flash.get("resume"):
        st.info(bulk_flash["resume"])
        st.page_link("pages/2_Lancer.py", label="Aller à « Lancer »", icon="▶️")

open_items = [i for g in GATE_TITLES for i in queue.open_items(g)]
if not open_items:
    st.success("Aucun point de revue ouvert.")
else:
    gates = sorted({i.gate for i in open_items})
    gate = st.selectbox("Porte", ["Toutes"] + gates, format_func=lambda g: g if g == "Toutes" else GATE_TITLES[g])
    shown = [i for i in open_items if gate == "Toutes" or i.gate == gate]
    st.caption(f"{len(shown)} point(s) ouvert(s)" + (f" ; les {MAX_SHOWN} premiers sont affichés (fermez-les puis rechargez)."
                                                      if len(shown) > MAX_SHOWN else "."))
    if gate != "Toutes":
        with st.expander(f"Fermer tous les points ouverts de {gate} d'un coup ({len(shown)})"):
            st.warning("Tous les points ouverts de cette porte reçoivent la MÊME décision, sans relecture individuelle. "
                       "Chaque point garde ses contrôles (par exemple le PDF de G3). Le journal note « décision groupée ».")
            with st.form(f"bulk_{gate}"):
                bulk_decision = st.radio("Décision pour tous", allowed_decisions(gate),
                                         format_func=lambda d: f"{d} : {DECISION_HELP.get(d, '')}", key=f"bd_{gate}")
                bulk_why = st.text_area("Justification (obligatoire)", key=f"bw_{gate}")
                bulk_ok = st.checkbox(f"Je confirme appliquer cette décision aux {len(shown)} points de {gate}", key=f"bc_{gate}")
                bulk_resume = st.checkbox("Reprendre le pipeline juste après (s'il ne reste aucun point ouvert)", key=f"br_{gate}")
                if st.form_submit_button(f"Fermer les {len(shown)} points"):
                    if not bulk_ok:
                        st.error("Cochez la confirmation pour fermer tous les points.")
                    else:
                        try:
                            result = close_gate_items(store, queue, gate, bulk_decision, reviewer, bulk_why)
                        except SLRError as exc:
                            st.error(str(exc))
                        else:
                            st.session_state["bulk_flash"] = {
                                "ok": f"{len(result.closed)} point(s) de {gate} fermé(s) : {bulk_decision}." if result.closed else "",
                                "failed": result.failed,
                                "resume": resume_after_close(launcher, store, queue) if bulk_resume else ""}
                            st.rerun()
        with st.expander(f"Sélection multiple : cocher les points à traiter ensemble ({len(shown)})"):
            st.caption("Cochez les points voulus, choisissez la décision et écrivez UNE justification pour toute la sélection. "
                       "Chaque point garde ses contrôles. Pour un cas particulier, ouvrez le point plus bas.")
            listed = shown[:MAX_SELECT]
            ids = [i.id for i in listed]

            def set_all(value: bool) -> None:
                for item_id in ids:
                    st.session_state[f"sel_{item_id}"] = value

            b_all, b_none = st.columns(2)
            b_all.button("Tout sélectionner", on_click=set_all, args=(True,), key=f"selall_{gate}")
            b_none.button("Tout désélectionner", on_click=set_all, args=(False,), key=f"selnone_{gate}")
            for i in listed:
                st.checkbox(f"{i.id} : {i.reason[:110]}", key=f"sel_{i.id}")
            if len(shown) > MAX_SELECT:
                st.caption(f"Seuls les {MAX_SELECT} premiers points sont proposés ; traitez-les puis rechargez.")
            chosen = [i for i in ids if st.session_state.get(f"sel_{i}")]
            sel_decision = st.radio("Décision pour la sélection", allowed_decisions(gate),
                                    format_func=lambda d: f"{d} : {DECISION_HELP.get(d, '')}", key=f"sd_{gate}")
            sel_why = st.text_area("Justification (obligatoire)", key=f"sw_{gate}")
            sel_resume = st.checkbox("Reprendre le pipeline juste après (s'il ne reste aucun point ouvert)", key=f"sr_{gate}")
            if st.button(f"Appliquer à {len(chosen)} point(s) sélectionné(s)", key=f"sa_{gate}", disabled=not chosen):
                try:
                    result = close_selected_items(store, queue, gate, chosen, sel_decision, reviewer, sel_why)
                except SLRError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["bulk_flash"] = {
                        "ok": f"{len(result.closed)} point(s) de {gate} fermé(s) : {sel_decision}." if result.closed else "",
                        "failed": result.failed,
                        "resume": resume_after_close(launcher, store, queue) if sel_resume else ""}
                    st.rerun()
    for item in shown[:MAX_SHOWN]:
        ctx = item_context(store, item)
        with st.expander(f"{item.id} : {ctx.title[:110]}", expanded=len(shown) == 1):
            for label, text in ctx.lines:
                st.markdown(f"**{label}**")
                st.text(text)
            if item.gate == "G6":
                st.page_link("pages/3_Rapport.py", label="Relire le brouillon et retirer des phrases", icon="📄")
            if item.gate == "G3":
                st.markdown(f"**Emplacement du PDF** : `{ctx.pdf_target}`")
                upload = st.file_uploader("Déposer le PDF", type=["pdf"], key=f"up_{item.id}")
                if upload is not None and st.button("Enregistrer ce PDF", key=f"save_{item.id}"):
                    problem = deposit_pdf(store, item.target_id, upload.getvalue())
                    if problem:
                        st.error(f"PDF refusé : {problem}")
                    else:
                        st.success("PDF enregistré et contrôlé. Choisissez maintenant « provided » ci-dessous.")
            if item.id == GATE_ITEM:
                try:
                    protocol = read_protocol(store)
                except SLRError as exc:
                    st.error(f"protocole illisible : {exc}")
                    protocol = None
                if protocol is not None:
                    if st.checkbox("Modifier le protocole avant d'approuver", key="pf_show"):
                        st.caption("Les questions ne se modifient pas ici (créez un nouveau run pour les changer). "
                                   "Les requêtes de recherche sont reconstruites à partir des concepts quand G1 est approuvée.")
                        with st.form("edit_protocol"):
                            st.markdown("**Facettes** (une facette bloquante manquante fait abstenir toute la section)")
                            for f in protocol.facets:
                                c1, c2, c3 = st.columns([3, 3, 6])
                                c1.checkbox(f"{f.id} ({f.rq_id}) bloquante", value=f.blocking, key=f"pf_b_{f.id}")
                                c2.text_input("Libellé", value=f.label, key=f"pf_l_{f.id}", label_visibility="collapsed")
                                c3.text_input("Description", value=f.description, key=f"pf_d_{f.id}", label_visibility="collapsed")
                            st.markdown("**Critères d'inclusion et d'exclusion**")
                            for c in protocol.criteria.inclusion + protocol.criteria.exclusion:
                                st.text_input(c.id, value=c.text, key=f"pf_c_{c.id}")
                            st.markdown("**Concepts de recherche** (un terme par ligne ; au moins 2)")
                            for k in protocol.concepts:
                                st.text_input(f"{k.id} : libellé", value=k.label, key=f"pf_kl_{k.id}")
                                st.text_area(f"{k.id} : termes", value="\n".join(k.terms), key=f"pf_kt_{k.id}")
                            pf_why = st.text_input("Raison de la modification (obligatoire)", key="pf_why")
                            if st.form_submit_button("Enregistrer les modifications"):
                                try:
                                    changes = apply_protocol_edits(
                                        store, queue, reviewer, pf_why,
                                        facets={f.id: {"blocking": st.session_state[f"pf_b_{f.id}"], "label": st.session_state[f"pf_l_{f.id}"],
                                                       "description": st.session_state[f"pf_d_{f.id}"]} for f in protocol.facets},
                                        criteria={c.id: st.session_state[f"pf_c_{c.id}"]
                                                  for c in protocol.criteria.inclusion + protocol.criteria.exclusion},
                                        concepts={k.id: {"label": st.session_state[f"pf_kl_{k.id}"],
                                                         "terms": st.session_state[f"pf_kt_{k.id}"].splitlines()} for k in protocol.concepts})
                                except SLRError as exc:
                                    st.error(str(exc))
                                else:
                                    st.session_state["protocol_flash"] = "Protocole modifié : " + " ; ".join(changes)
                                    st.rerun()
            options = allowed_decisions(item.gate)
            with st.form(f"form_{item.id}"):
                decision = st.radio("Décision", options, format_func=lambda d: f"{d} : {DECISION_HELP.get(d, '')}", key=f"d_{item.id}")
                why = st.text_area("Justification (obligatoire)", key=f"w_{item.id}")
                one_resume = st.checkbox("Reprendre le pipeline juste après (s'il ne reste aucun point ouvert)", key=f"r_{item.id}")
                if st.form_submit_button("Fermer ce point"):
                    try:
                        closed = close_review_item(store, queue, item.id, decision, reviewer, why)
                    except SLRError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state["bulk_flash"] = {
                            "ok": f"Fermé : {closed.id} → {closed.decision} par {closed.decided_by}.", "failed": [],
                            "resume": resume_after_close(launcher, store, queue) if one_resume else ""}
                        st.rerun()

closed_items = [i for i in queue.list_items(status="closed")]
with st.expander(f"Décisions déjà prises ({len(closed_items)})"):
    st.dataframe([{"Point": i.id, "Décision": i.decision, "Par": i.decided_by, "Quand": i.decided_at,
                   "Justification": i.justification} for i in reversed(closed_items[-100:])],
                 hide_index=True)