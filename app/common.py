"""Éléments partagés par les pages Streamlit : chemins, barre latérale (run + nom du relecteur), lanceur unique.

Les pages restent fines : toute la logique est dans slrresearch/ui, slrresearch/hitl et slrresearch/orchestrator.
Lancer depuis la racine du projet :  python -m streamlit run app\\Home.py
"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:  # `streamlit run app\Home.py` ne met pas la racine du projet dans sys.path
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from slrresearch.core.errors import SLRError  # noqa: E402
from slrresearch.core.store import RunStore  # noqa: E402
from slrresearch.ui.launcher import RunLauncher  # noqa: E402
from slrresearch.ui.overview import list_runs, valid_run_id  # noqa: E402


def runs_root() -> Path:
    """Dossier des runs : variable SLR_RUNS_ROOT, sinon « runs » (comme `python cli.py`, relatif au dossier courant)."""
    return Path(os.environ.get("SLR_RUNS_ROOT", "runs"))


@st.cache_resource
def get_launcher(root: str) -> RunLauncher:
    """Un seul lanceur par processus : deux onglets du navigateur ne peuvent pas lancer deux runs en même temps."""
    return RunLauncher(root)


def sidebar() -> tuple[RunStore | None, str]:
    """Barre latérale : choix du run, création d'un run, nom du relecteur. Renvoie (store ou None, nom)."""
    root = runs_root()
    with st.sidebar:
        st.header("SLRResearchAI")
        runs = list_runs(root)
        current = st.session_state.get("current_run")
        if runs:
            index = runs.index(current) if current in runs else 0
            chosen = st.selectbox("Run", runs, index=index)
            st.session_state["current_run"] = chosen
        else:
            st.session_state["current_run"] = None
            st.info("Aucun run. Créez-en un ci-dessous.")
        with st.form("new_run", clear_on_submit=True):
            new_id = st.text_input("Nouveau run (identifiant)", help="Lettres, chiffres, _ et - seulement.")
            if st.form_submit_button("Créer") and new_id:
                if valid_run_id(new_id.strip()):
                    RunStore(root, new_id.strip())
                    st.session_state["current_run"] = new_id.strip()
                    st.rerun()
                else:
                    st.error("Identifiant invalide : lettres, chiffres, _ et - seulement.")
        name = st.text_input("Votre nom (relecteur)", value=st.session_state.get("reviewer_name", ""),
                             help="Enregistré avec chaque décision (qui, quand, pourquoi).").strip()
        st.session_state["reviewer_name"] = name
        st.caption(f"Dossier des runs : {root}")
    run_id = st.session_state.get("current_run")
    if not run_id:
        return None, name
    try:
        return RunStore(root, run_id), name
    except (ValueError, SLRError) as exc:
        st.error(str(exc))
        return None, name


def require_run() -> tuple[RunStore, str]:
    """Pour les pages qui ont besoin d'un run : affiche la barre latérale et s'arrête proprement s'il n'y en a pas."""
    store, name = sidebar()
    if store is None:
        st.title("SLRResearchAI")
        st.warning("Choisissez ou créez un run dans la barre latérale.")
        st.stop()
    return store, name