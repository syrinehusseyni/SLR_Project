"""Aide à la revue G4 : pour chaque article à revoir, affiche les critères concernés avec note, confiance,
justification, citation et page, ainsi que l'identifiant du point G4 à fermer.

  python show_quality_review.py --run-id demo
  python show_quality_review.py --run-id demo --paper arxiv-2308-06610
"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="show_quality_review.py")
    parser.add_argument("--root", default="runs")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--paper", default="", help="n'afficher qu'un article")
    args = parser.parse_args(argv)
    path = Path(args.root) / args.run_id / "artifacts" / "quality.json"
    if not path.exists():
        print(f"Artefact introuvable : {path}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    shown = 0
    for paper in data["papers"]:
        if args.paper and paper["paper_id"] != args.paper:
            continue
        flagged = [a for a in paper["assessments"] if a["status"] in ("human_review", "llm_error")]
        if not flagged:
            continue
        shown += 1
        print("=" * 100)
        print(f"{paper['paper_id']}  [{paper['status']}]")
        if paper["review_item_id"]:
            print(f"Point G4 : {paper['review_item_id']}")
        for item in flagged:
            confidence = "" if item["confidence"] is None else f"{item['confidence']:.2f}"
            print(f"\n  {item['criterion_id']}  note={item['rating']}  confiance={confidence}  statut={item['status']}")
            if item["rationale"]:
                print(f"    justification : {item['rationale']}")
            if item["quote"]:
                print(f"    citation (page {item['page']}, {item['chunk_id']}) : {item['quote']}")
            if item["note"]:
                print(f"    note du programme : {item['note']}")
    if not shown:
        print("Aucun article à revoir.")
    else:
        print("\nRappel : « approved » valide TOUS les critères listés d'un article ; « rejected » les rejette tous (ils ne seront pas utilisés).")
    return 0


if __name__ == "__main__":
    sys.exit(main())