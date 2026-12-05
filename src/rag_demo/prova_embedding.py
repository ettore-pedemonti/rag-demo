"""Vedere da vicino gli embedding su 4 frasi.

Domanda dell'esperimento: per il modello conta di più il significato o la lingua?
Si lancia con: uv run python -m rag_demo.prova_embedding
"""

import numpy as np
import ollama

MODELLO_EMBEDDING = "qwen3-embedding:0.6b"

FRASI = {
    "Q (domanda, it)": "bicicletta leggera per andare su strada",
    "A (annuncio, it)": "Bici da corsa in carbonio, leggerissima, taglia 54",
    "B (annuncio, es)": "Bicicleta de carretera de carbono, muy ligera, talla 54",
    "C (annuncio, it)": "Lavatrice da 8 kg in classe A, poco usata",
}


def coseno(u: np.ndarray, v: np.ndarray) -> float:
    """Similarità coseno: prodotto scalare diviso il prodotto delle lunghezze."""
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))  # @ = prodotto scalare


def main() -> None:
    # Una sola chiamata per tutte le frasi: Ollama calcola gli embedding in blocco (batch).
    risposta = ollama.embed(model=MODELLO_EMBEDDING, input=list(FRASI.values()))
    vettori = [np.array(e) for e in risposta.embeddings]

    q = vettori[0]
    print(f"Dimensione di ogni vettore: {len(q)}")
    print(f"Primi 5 numeri del vettore di Q: {np.round(q[:5], 4)}")
    print(f"Lunghezza (norma) del vettore di Q: {np.linalg.norm(q):.4f}\n")

    etichette = list(FRASI)
    print("Similarità coseno (1 = stessa direzione, 0 = nessuna relazione):")
    for i in range(len(etichette)):
        for j in range(i + 1, len(etichette)):
            print(f"  {etichette[i]:18} ↔ {etichette[j]:18} {coseno(vettori[i], vettori[j]):.3f}")


if __name__ == "__main__":
    main()