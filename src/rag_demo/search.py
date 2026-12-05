"""Ricerca semantica su Qdrant, con filtri facoltativi sul payload."""

import argparse
import time

import ollama
from qdrant_client import QdrantClient, models

URL_QDRANT = "http://127.0.0.1:6333"                # il container Docker, raggiungibile solo da questo PC
COLLEZIONE = "annunci"
MODELLO_EMBEDDING = "qwen3-embedding:0.6b"          # lo stesso di embed.py: vettori di modelli diversi non sono confrontabili
TOP_K = 5


def embedding_domanda(domanda: str) -> tuple[list[float], float, float]:
    """Trasforma la domanda in vettore; restituisce vettore, secondi totali e secondi di caricamento del modello."""
    inizio = time.perf_counter()
    risposta = ollama.embed(model=MODELLO_EMBEDDING, input=domanda)
    secondi = time.perf_counter() - inizio
    caricamento = (risposta.load_duration or 0) / 1e9                # Ollama misura in nanosecondi; può mancare
    return risposta.embeddings[0], secondi, caricamento              # un testo in ingresso, quindi un vettore


def costruisci_filtro(lingua: str | None, categoria: str | None, prezzo_max: int | None) -> models.Filter | None:
    """Traduce gli argomenti in un filtro Qdrant; None se non c'è nessun filtro."""
    condizioni = []
    if lingua:
        condizioni.append(models.FieldCondition(key="lingua", match=models.MatchValue(value=lingua)))
    if categoria:
        condizioni.append(models.FieldCondition(key="categoria", match=models.MatchValue(value=categoria)))
    if prezzo_max is not None:
        condizioni.append(models.FieldCondition(key="prezzo", range=models.Range(lte=prezzo_max)))
    return models.Filter(must=condizioni) if condizioni else None    # must = AND fra le condizioni


def cerca(client: QdrantClient, vettore: list[float], filtro: models.Filter | None) -> tuple[list[models.ScoredPoint], float]:
    """Chiede a Qdrant i TOP_K punti più vicini che rispettano il filtro; restituisce punti e secondi."""
    inizio = time.perf_counter()
    risultati = client.query_points(
        collection_name=COLLEZIONE,
        query=vettore,
        query_filter=filtro,                        # applicato durante la ricerca, non dopo
        limit=TOP_K,
        with_payload=True,
    )
    return risultati.points, time.perf_counter() - inizio


def main() -> None:
    parser = argparse.ArgumentParser(description="Ricerca semantica sugli annunci")
    parser.add_argument("domanda")
    parser.add_argument("--atteso", help="concetto atteso, es. C001 (ground truth)")
    parser.add_argument("--lingua", help="filtro sulla lingua: it, es, de, en")
    parser.add_argument("--categoria", help="filtro sulla categoria, scritta come nel dataset")
    parser.add_argument("--prezzo-max", type=int, help="filtro: prezzo massimo in euro")
    args = parser.parse_args()

    vettore, secondi_embedding, secondi_caricamento = embedding_domanda(args.domanda)
    filtro = costruisci_filtro(args.lingua, args.categoria, args.prezzo_max)
    client = QdrantClient(url=URL_QDRANT)
    punti, secondi_ricerca = cerca(client, vettore, filtro)

    print(f"Domanda: {args.domanda}")
    print(f"Filtri: lingua={args.lingua} categoria={args.categoria} prezzo_max={args.prezzo_max}")
    print(f"Embedding: {secondi_embedding * 1000:.0f} ms (di cui caricamento del modello {secondi_caricamento * 1000:.0f} ms)")
    print(f"Ricerca in Qdrant: {secondi_ricerca * 1000:.1f} ms")
    for posizione, punto in enumerate(punti, start=1):
        p = punto.payload
        segno = ""
        if args.atteso:
            segno = "✓" if p["concetto_id"] == args.atteso else "✗"
        print(f"{posizione}. {segno} {punto.score:.3f}  {p['id_annuncio']}  [{p['lingua']}]  {p['prezzo']} €  {p['categoria']}  {p['titolo']}")
    if args.atteso:
        trovati = sum(punto.payload["concetto_id"] == args.atteso for punto in punti)
        possibili = 1 if args.lingua else 4                 # con il filtro sulla lingua c'è un solo annuncio giusto
        print(f"Annunci del concetto {args.atteso} nei primi {TOP_K}: {trovati} su {possibili}")


if __name__ == "__main__":
    main()
