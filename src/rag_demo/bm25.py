"""Ricerca per parole chiave (BM25) sui 1000 annunci, con controllo della ground truth."""

import argparse
import json
import re
import time
from pathlib import Path

from rank_bm25 import BM25Okapi

# stesso file usato da index.py; i comandi si lanciano dalla radice del progetto
PERCORSO_ANNUNCI = Path("data/annunci.jsonl")


def tokenizza(testo: str) -> list[str]:
    """Minuscole e solo sequenze di lettere/cifre (stessa funzione per annunci e domande)."""
    return re.findall(r"\w+", testo.lower())


def testo_annuncio(annuncio: dict) -> str:
    """Titolo + descrizione: lo stesso contenuto da cui sono stati calcolati gli embedding."""
    return f"{annuncio['titolo']}. {annuncio['descrizione']}"


def leggi_annunci() -> list[dict]:
    """Un annuncio per riga del JSONL, nell'ordine del file."""
    with PERCORSO_ANNUNCI.open(encoding="utf-8") as f:
        return [json.loads(riga) for riga in f if riga.strip()]


def costruisci_indice(annunci: list[dict]) -> BM25Okapi:
    """Indice BM25: ogni annuncio diventa una lista di parole."""
    corpus = [tokenizza(testo_annuncio(a)) for a in annunci]
    return BM25Okapi(corpus)


def cerca(bm25: BM25Okapi, annunci: list[dict], domanda: str, k: int = 5) -> list[tuple[dict, float]]:
    """I k annunci con punteggio BM25 più alto, con il loro punteggio."""
    punteggi = bm25.get_scores(tokenizza(domanda))
    migliori = sorted(range(len(annunci)), key=lambda i: punteggi[i], reverse=True)[:k]
    return [(annunci[i], float(punteggi[i])) for i in migliori]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ricerca BM25 sugli annunci")
    parser.add_argument("domanda", help="testo della domanda")
    parser.add_argument("--atteso", help="concetto atteso, es. C001 (ground truth)")
    args = parser.parse_args()

    annunci = leggi_annunci()

    # tempo di costruzione dell'indice: va fatto una volta, non a ogni domanda
    t0 = time.perf_counter()
    bm25 = costruisci_indice(annunci)
    t_indice = (time.perf_counter() - t0) * 1000

    parole = tokenizza(args.domanda)
    print(f"Domanda: {args.domanda!r}")
    print("IDF: " + ", ".join(f"{p} {bm25.idf.get(p, 0.0):.3f}" for p in parole))

    # tempo della singola ricerca
    t0 = time.perf_counter()
    risultati = cerca(bm25, annunci, args.domanda)
    t_ricerca = (time.perf_counter() - t0) * 1000

    giusti = 0
    for pos, (a, punteggio) in enumerate(risultati, start=1):
        ok = args.atteso is not None and a["concetto_id"] == args.atteso
        giusti += ok
        segno = "✓" if ok else ("✗" if args.atteso else " ")
        # parole della domanda presenti nel testo dell'annuncio: spiegano il punteggio
        trovate = sorted(set(parole) & set(tokenizza(testo_annuncio(a))))
        print(f"{pos}. {segno} {punteggio:6.3f}  {a['id']}  {a['titolo']}")
        print(f"      parole in comune: {', '.join(trovate)}")

    if args.atteso:
        print(f"\nGiusti nei primi 5: {giusti} su 4")
    print(f"Tempi: indice {t_indice:.1f} ms (una volta), ricerca {t_ricerca:.2f} ms")


if __name__ == "__main__":
    main()