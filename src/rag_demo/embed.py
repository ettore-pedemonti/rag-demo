"""Calcola gli embedding di tutti gli annunci e li salva su disco.

Diventa vettore solo titolo + descrizione (il contenuto da cercare per significato);
prezzo, città, lingua e categoria restano campi strutturati, usati come filtri in Qdrant.
Si lancia con: uv run python -m rag_demo.embed
"""

import json
import statistics
import time

import numpy as np
import ollama

from rag_demo.dataset import FILE_ANNUNCI, RADICE

MODELLO_EMBEDDING = "qwen3-embedding:0.6b"
FILE_EMBEDDING = RADICE / "data" / "embedding.npz"
DIMENSIONE_BATCH = 32  # testi per richiesta: meno richieste, ma ognuna più pesante


def testo_da_indicizzare(annuncio: dict) -> str:
    """Il testo che diventa vettore: solo la parte descrittiva dell'annuncio."""
    return f"{annuncio['titolo']}. {annuncio['descrizione']}"


def main() -> None:
    with FILE_ANNUNCI.open(encoding="utf-8") as f:
        annunci = [json.loads(riga) for riga in f if riga.strip()]
    testi = [testo_da_indicizzare(a) for a in annunci]

    # Riscaldamento: carica il modello prima di misurare, così il cold start non sporca i tempi.
    ollama.embed(model=MODELLO_EMBEDDING, input="riscaldamento")

    vettori: list[list[float]] = []
    tempi_batch: list[float] = []
    inizio = time.perf_counter()
    for i in range(0, len(testi), DIMENSIONE_BATCH):
        blocco = testi[i : i + DIMENSIONE_BATCH]
        t0 = time.perf_counter()
        risposta = ollama.embed(model=MODELLO_EMBEDDING, input=blocco)
        tempi_batch.append(time.perf_counter() - t0)
        vettori.extend(risposta.embeddings)
    totale = time.perf_counter() - inizio

    # float32: metà memoria di float64, precisione più che sufficiente per confrontare vettori.
    matrice = np.array(vettori, dtype=np.float32)
    np.savez(FILE_EMBEDDING, ids=np.array([a["id"] for a in annunci]),
             vettori=matrice, modello=MODELLO_EMBEDDING)

    norme = np.linalg.norm(matrice, axis=1)  # una norma per riga, cioè per annuncio
    percentili = statistics.quantiles(tempi_batch, n=100)
    print(f"Annunci: {len(annunci)} — matrice {matrice.shape}, "
          f"{matrice.nbytes / 1e6:.1f} MB ({FILE_EMBEDDING.name})")
    print(f"Tempo totale: {totale:.1f} s — {len(annunci) / totale:.0f} annunci al secondo")
    print(f"Per batch da {DIMENSIONE_BATCH}: p50 {percentili[49] * 1000:.0f} ms, "
          f"p95 {percentili[94] * 1000:.0f} ms")
    print(f"Norme dei vettori: min {norme.min():.4f}, max {norme.max():.4f}")


if __name__ == "__main__":
    main()