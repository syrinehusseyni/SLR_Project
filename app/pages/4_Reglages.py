"""Réglages du run (budgets, pauses, seuils) et configuration du serveur en lecture seule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from common import get_launcher, require_run, runs_root  # noqa: E402
from slrresearch.core.config import load_settings  # noqa: E402
from slrresearch.core.errors import SLRError  # noqa: E402
from slrresearch.orchestrator.stages import load_options  # noqa: E402
from slrresearch.ui.failures import auto_max_calls  # noqa: E402
from slrresearch.ui.launcher import DEFAULT_OPTIONS_PATH  # noqa: E402
from slrresearch.ui.run_settings import (FIELDS, SettingsError, load_overrides, reset_overrides,  # noqa: E402
                                         update_overrides)
from slrresearch.ui.server_config import describe  # noqa: E402

st.set_page_config(page_title="Réglages · SLRResearchAI", page_icon="⚙️", layout="wide")
store, reviewer = require_run()
launcher = get_launcher(str(runs_root()))

st.title("Réglages")
st.caption(f"Ces réglages ne concernent que le run « {store.run_id} » et sont enregistrés avec lui. "
           "Ce que vous ne changez pas garde sa valeur par défaut.")
if launcher.is_running():
    st.info("Un lancement est en cours : les nouveaux réglages seront pris en compte à sa prochaine reprise.")

flash = st.session_state.pop("settings_flash", None)
if flash:
    st.success(flash)

try:
    base = load_options(DEFAULT_OPTIONS_PATH)
except SLRError:
    st.error("Configuration du serveur incomplète : les valeurs par défaut sont illisibles. Contactez l'administrateur.")
    st.stop()
try:
    overrides = load_overrides(store)
except SettingsError as exc:
    st.error(str(exc))
    if st.button("Rétablir les valeurs par défaut", key="reset_broken"):
        reset_overrides(store)
        st.rerun()
    st.stop()

artifacts_dir = store.artifact_path("state").parent


def shown_value(f):
    """Valeur affichée : réglage du run, sinon budget calculé automatiquement, sinon valeur par défaut."""
    if f.key in overrides:
        return overrides[f.key]
    if f.option == "max_calls":
        auto = auto_max_calls(artifacts_dir, f.step)
        current = base.get(f.step, {}).get("max_calls")
        if auto is not None and current is not None:
            return max(current, auto)
    return base.get(f.step, {}).get(f.option)


fields = [f for f in FIELDS if shown_value(f) is not None]
shown = {f.key: shown_value(f) for f in fields}

with st.form("run_settings"):
    new_values = {}
    for group in dict.fromkeys(f.group for f in fields):
        with st.expander(group, expanded=group == "Recherche"):
            for f in (x for x in fields if x.group == group):
                value = shown[f.key]
                label = f.label + ("  (modifié)" if f.key in overrides else "")
                if f.kind == "int":
                    new_values[f.key] = st.number_input(label, min_value=int(f.low), max_value=int(f.high), value=int(value),
                                                        step=1, help=f.help or None, key=f"rs_{f.step}_{f.option}")
                else:
                    new_values[f.key] = st.number_input(label, min_value=float(f.low), max_value=float(f.high),
                                                        value=float(value), step=0.1 if f.high <= 1 else 1.0, format="%.2f",
                                                        help=f.help or None, key=f"rs_{f.step}_{f.option}")
    if st.form_submit_button("Enregistrer les réglages", type="primary"):
        try:
            changes = update_overrides(store, new_values, shown)
        except SLRError as exc:
            st.error(str(exc))
        else:
            st.session_state["settings_flash"] = ("Réglages enregistrés : " + " ; ".join(changes)) if changes else "Aucun changement."
            st.rerun()

if overrides:
    st.subheader("Réglages modifiés pour ce run")
    st.dataframe([{"Étape": step, "Réglage": option, "Valeur": value} for (step, option), value in sorted(overrides.items())],
                 hide_index=True)
if st.button("Rétablir les valeurs par défaut", disabled=not overrides):
    reset_overrides(store)
    for key in [k for k in st.session_state if str(k).startswith("rs_")]:
        del st.session_state[key]
    st.session_state["settings_flash"] = "Valeurs par défaut rétablies."
    st.rerun()

st.divider()
st.subheader("Configuration du serveur (lecture seule)")
st.caption("Définie par l'administrateur du serveur. Les clés ne sont jamais affichées : seulement « présente » ou « absente ».")
try:
    view = describe(load_settings())
except SLRError as exc:
    st.error("Configuration du serveur incomplète. Contactez l'administrateur.")
    with st.expander("Détails techniques"):
        st.code(str(exc))
else:
    def key_text(present):
        return "non nécessaire" if present is None else ("présente" if present else "ABSENTE")
    st.dataframe([{"Rôle": r.label, "Fournisseur": r.provider, "Modèle": r.model, "Clé": key_text(r.key_present)}
                  for r in view.roles], hide_index=True)
    st.markdown(f"**Embeddings** : {view.embedding_provider} · {view.embedding_model} · clé {key_text(view.embedding_key_present)}")
    if view.judge_independent:
        st.success("Le juge de fidélité est un autre modèle que l'extracteur.")
    else:
        st.error("Configuration du serveur incomplète : le juge est le même modèle que l'extracteur. Contactez l'administrateur.")