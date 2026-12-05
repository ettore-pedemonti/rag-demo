"""Ricerca ibrida, vettoriale + BM25 fuse con Reciprocal Rank Fusion (RRF)."""

import argparse
import time

import ollama
from qdrant_client import QdrantClient

from rag_demo.bm25 import cerca as cerca_bm25
from rag_demo.bm25 import costruisci_indice, leggi_annunci

URL_QDRANT = "http://127.0.0.1:6333"
COLLEZIONE = "annunci"
MODELLO_EMBEDDING = "qwen3-embedding:0.6b"
CANDIDATI = 20  # quanti risultati prende ciascun metodo prima della fusione
K_RRF = 60      # costante del lavoro originale sulla RRF (Cormack, Clarke, Büttcher, 2009)
TOP_K = 5       # quanti risultati finali mostriamo (e su cui contiamo i giusti)


def cerca_vettoriale(client: QdrantClient, domanda: str, n: int) -> list[str]:
    """Id degli annunci più vicini alla domanda, in ordine: il primo è il più simile."""
    vettore = ollama.embed(model=MODELLO_EMBEDDING, input=domanda).embeddings[0]
    risposta = client.query_points(collection_name=COLLEZIONE, query=vettore, limit=n, with_payload=True)
    return [p.payload["id_annuncio"] for p in risposta.points]


def fondi_rrf(classifiche: list[list[str]], k: int = K_RRF) -> list[tuple[str, float]]:
    """Ogni annuncio riceve 1 / (k + posizione) da ogni classifica in cui compare; i contributi si sommano."""
    punteggi: dict[str, float] = {}
    for classifica in classifiche:
        for posizione, id_annuncio in enumerate(classifica, start=1):
            punteggi[id_annuncio] = punteggi.get(id_annuncio, 0.0) + 1 / (k + posizione)
    # dal punteggio più alto al più basso; a parità resta l'ordine di inserimento (prima la vettoriale)
    return sorted(punteggi.items(), key=lambda x: x[1], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ricerca ibrida: vettoriale + BM25 con RRF")
    parser.add_argument("domanda", help="testo della domanda")
    parser.add_argument("--atteso", help="concetto atteso, es. C001 (ground truth)")
    args = parser.parse_args()

    annunci = leggi_annunci()
    per_id = {a["id"]: a for a in annunci}  # per ritrovare titolo e concetto da un id
    bm25 = costruisci_indice(annunci)
    client = QdrantClient(url=URL_QDRANT)

    # 1. le due classifiche, ognuna con CANDIDATI risultati
    t0 = time.perf_counter()
    vett = cerca_vettoriale(client, args.domanda, CANDIDATI)
    t_vett = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    bm = [a["id"] for a, _ in cerca_bm25(bm25, annunci, args.domanda, k=CANDIDATI)]
    t_bm = (time.perf_counter() - t0) * 1000

    # 2. la fusione
    t0 = time.perf_counter()
    fusa = fondi_rrf([vett, bm])
    t_rrf = (time.perf_counter() - t0) * 1000

    def giusto(id_annuncio: str) -> bool:
        return args.atteso is not None and per_id[id_annuncio]["concetto_id"] == args.atteso

    def posizione(id_annuncio: str, classifica: list[str]) -> str:
        """Posizione nella classifica di un metodo, o '—' se non c'è fra i CANDIDATI."""
        return str(classifica.index(id_annuncio) + 1) if id_annuncio in classifica else "—"

    # 3. primi 5 dei due metodi separati, per confronto
    for nome, classifica in (("Vettoriale", vett), ("BM25", bm)):
        primi = classifica[:TOP_K]
        print(f"{nome}: giusti nei primi {TOP_K} = {sum(giusto(i) for i in primi)} su 4  ({', '.join(primi)})")

    # 4. primi 5 della ricerca ibrida, con la posizione che ogni annuncio aveva nelle due classifiche
    print(f"\nIbrida (RRF, k={K_RRF}, {CANDIDATI} candidati per metodo):")
    for pos, (id_annuncio, punteggio) in enumerate(fusa[:TOP_K], start=1):
        segno = "✓" if giusto(id_annuncio) else ("✗" if args.atteso else " ")
        print(f"{pos}. {segno} {punteggio:.5f}  {id_annuncio:<8} vett {posizione(id_annuncio, vett):>2}  "
              f"bm25 {posizione(id_annuncio, bm):>2}  {per_id[id_annuncio]['titolo']}")
    print(f"Ibrida: giusti nei primi {TOP_K} = {sum(giusto(i) for i, _ in fusa[:TOP_K])} su 4")

    print(f"\nTempi: vettoriale {t_vett:.1f} ms (embedding + Qdrant), BM25 {t_bm:.2f} ms, fusione {t_rrf:.3f} ms")


if __name__ == "__main__":
    main()