"""Explique pourquoi une citation du juge n'est pas retrouvée dans son chunk (critère en llm_error).

  python diagnose_quote.py --run-id demo --paper doi-10-64898-2026-09-25-26364021 --criterion Q5

Affiche la citation, le chunk cité et l'endroit où ils divergent (espaces, tirets, ligatures, exposants collés...).
"""
import argparse
import difflib
import json
import re
import sys
from pathlib import Path


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="diagnose_quote.py")
    parser.add_argument("--root", default="runs")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--paper", required=True)
    parser.add_argument("--criterion", required=True)
    args = parser.parse_args(argv)
    run = Path(args.root) / args.run_id
    quality = json.loads((run / "artifacts" / "quality.json").read_text(encoding="utf-8"))
    paper = next((p for p in quality["papers"] if p["paper_id"] == args.paper), None)
    item = next((a for a in paper["assessments"] if a["criterion_id"] == args.criterion), None) if paper else None
    if item is None:
        print("Article ou critère introuvable dans quality.json.")
        return 1
    print(f"Critère {args.criterion} : statut={item['status']} note={item['rating']} chunk_id={item['chunk_id']!r}")
    print(f"\nCITATION DU JUGE ({len(item['quote'])} caractères) :\n{item['quote']!r}")
    index = json.loads((run / "artifacts" / "extraction.json").read_text(encoding="utf-8"))
    entry = next((p for p in index["papers"] if p["paper_id"] == args.paper and p["status"] == "extracted"), None)
    if entry is None:
        print("\nPapier non extrait : pas de chunk à comparer.")
        return 1
    text = json.loads((run / entry["file"]).read_text(encoding="utf-8"))
    chunks = {c["chunk_id"]: c["text"] for c in text["chunks"]}
    chunk = chunks.get(item["chunk_id"])
    if chunk is None:
        print(f"\nLe chunk_id {item['chunk_id']!r} n'existe pas dans ce papier : le juge a cité un chunk inexistant.")
        print("Chunks de ce papier :", ", ".join(list(chunks)[:15]), "..." if len(chunks) > 15 else "")
        return 0
    quote, flat_chunk = squash(item["quote"]), squash(chunk)
    if quote in flat_chunk:
        print("\nAprès normalisation des espaces et de la casse, la citation EST dans le chunk : le défaut vient de la normalisation plus stricte du programme.")
        return 0
    marks = re.compile(r"(?<=[a-z][.,;:!?)\]])\d{1,3}(?=\s|$)")
    if marks.sub("", quote) in marks.sub("", flat_chunk):
        found = sorted(set(re.findall(r"[A-Za-z]{2,}[.,;:!?)\]]\d{1,3}(?=\s|$)", chunk)))[:5]
        print("\nCAUSE : le PDF contient des numéros de renvoi collés après une ponctuation "
              f"(exemples : {found}) et le juge les a retirés en recopiant la citation.")
        print("Le contrôle de citation du stage qualité les ignore depuis le correctif `_quote_in_text`.")
        return 0
    low, high = 0, len(quote)                       # plus long début de citation présent dans le chunk (recherche dichotomique)
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (mid, high) if quote[:mid] in flat_chunk else (low, mid - 1)
    at = flat_chunk.find(quote[:low]) + low
    print(f"\nLe début de la citation est dans le chunk sur {low} caractères sur {len(quote)}, puis ils divergent :")
    print(f"  après : …{quote[max(0, low - 50):low]!r}")
    print(f"  la citation continue avec : {quote[low:low + 50]!r}")
    print(f"  le chunk continue avec    : {flat_chunk[at:at + 50]!r}")
    print("\nDébut du chunk cité :\n" + chunk[:700])
    return 0


if __name__ == "__main__":
    sys.exit(main())