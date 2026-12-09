"""Aperçu de l'étape 9 (lot 1) : écrit runs/<run-id>/synthesis_preview.md depuis les artefacts existants.

  python preview_synthesis.py --run-id demo

Aucun appel LLM. Les parties dont l'artefact manque sont simplement ignorées.
"""
import argparse
import sys
from pathlib import Path

from slrresearch.core.schemas.documents import DocumentsOutcome
from slrresearch.core.schemas.extraction import ExtractionOutcome
from slrresearch.core.schemas.facet_matrix import FacetMatrixOutcome
from slrresearch.core.schemas.facet_plan import FacetPlanOutcome
from slrresearch.core.schemas.quality import QualityOutcome
from slrresearch.core.schemas.screening import ScreeningOutcome
from slrresearch.core.schemas.search import SearchOutcome
from slrresearch.core.store import RunStore
from slrresearch.synthesis.prisma import build_prisma, render_prisma_markdown
from slrresearch.synthesis.tables import (
    build_quality_profile, build_study_table, render_quality_profile_markdown, render_study_table_markdown,
)


def build_preview(store) -> str:
    parts = ["# Aperçu de la synthèse (étape 9, lot 1)\n"]
    needed = [("search", SearchOutcome), ("screening", ScreeningOutcome),
              ("documents", DocumentsOutcome), ("extraction", ExtractionOutcome)]
    if all(store.exists(name) for name, _ in needed):
        loaded = {name: store.read_artifact(name, model) for name, model in needed}
        quality = store.read_artifact("quality", QualityOutcome) if store.exists("quality") else None
        parts += ["## Flux PRISMA\n", render_prisma_markdown(build_prisma(quality=quality, **loaded)), ""]
    else:
        parts += ["## Flux PRISMA\n", "Artefacts manquants : search, screening, documents ou extraction.", ""]
    if store.exists("facet_matrix") and store.exists("facet_plan"):
        table = build_study_table(store.read_artifact("facet_matrix", FacetMatrixOutcome),
                                  store.read_artifact("facet_plan", FacetPlanOutcome))
        parts += ["## Caractéristiques des études\n", render_study_table_markdown(table), ""]
    if store.exists("quality"):
        profile = build_quality_profile(store.read_artifact("quality", QualityOutcome))
        parts += ["## Profil qualité du reporting\n", render_quality_profile_markdown(profile), ""]
    return "\n".join(parts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="preview_synthesis.py")
    parser.add_argument("--root", default="runs")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    store = RunStore(Path(args.root), args.run_id)
    text = build_preview(store)
    out = Path(args.root) / args.run_id / "synthesis_preview.md"
    out.write_text(text, encoding="utf-8")
    print(f"Écrit : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())