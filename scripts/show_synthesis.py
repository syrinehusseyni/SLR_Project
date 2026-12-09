"""Affiche l'état de la synthèse d'un run : thèmes, erreurs avec leur cause, phrases vérifiées avec leurs citations.

  python show_synthesis.py --run-id demo
  python show_synthesis.py --run-id demo --errors      # seulement les thèmes en erreur et leur cause
"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="show_synthesis.py")
    parser.add_argument("--root", default="runs")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--errors", action="store_true", help="n'afficher que les thèmes en erreur")
    args = parser.parse_args(argv)
    path = Path(args.root) / args.run_id / "artifacts" / "synthesis.json"
    if not path.exists():
        print(f"Artefact introuvable : {path}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    evidence = {e["evidence_id"]: e for e in data["evidence"]}
    s = data["summary"]
    print(f"Plan : {data['plan']['source']} ; thèmes : {s['themes']} (rédigés {s['written']}, partiels {s['partial']}, "
          f"abstentions {s['abstained']}, erreurs {s['llm_error']}) ; phrases vérifiées {s['sentences_verified']}, "
          f"refusées {s['sentences_rejected']}")
    for theme in data["themes"]:
        if args.errors and theme["status"] != "llm_error":
            continue
        print(f"\n## {theme['rq_id']} · {theme['title']} [{theme['status']}]")
        if theme["note"]:
            print(f"   cause : {theme['note']}")
        if args.errors:
            continue
        for sentence in theme["sentences"]:
            cites = ", ".join(f"{evidence[e]['paper_id']} p.{evidence[e]['page']}" if evidence[e]["page"]
                              else f"{evidence[e]['paper_id']} (non rapporté)" for e in sentence["evidence_ids"] if e in evidence)
            mark = "-" if sentence["status"] == "verified" else "x REFUSÉE"
            print(f"{mark} {sentence['text']}  [{cites}]")
            for problem in sentence["problems"]:
                print(f"      problème : {problem}")
    return 0


if __name__ == "__main__":
    sys.exit(main())