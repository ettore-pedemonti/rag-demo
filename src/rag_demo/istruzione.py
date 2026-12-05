"""Le stesse domande con e senza l'istruzione di Qwen3-Embedding (solo ricerca vettoriale)."""

import ollama
from qdrant_client import QdrantClient

URL_QDRANT = "http://127.0.0.1:6333"
COLLEZIONE = "annunci"
MODELLO_EMBEDDING = "qwen3-embedding:0.6b"
TOP_K = 5

# compito predefinito della scheda del modello; l'istruzione va solo sulle domande, non sugli annunci
COMPITO = "Given a web search query, retrieve relevant passages that answer the query"

# le domande già provate, con il concetto atteso (ground truth)
DOMANDE = [
    ("smartphone usato in buono stato", "C001"),
    ("cellulare usato con batteria buona", "C001"),
    ("gebrauchtes Smartphone in gutem Zustand", "C001"),
    ("power bank 20000mAh", "C022"),
]


def con_istruzione(domanda: str) -> str:
    """Formato della scheda del modello: 'Instruct: <compito>' a capo 'Query:<domanda>'."""
    return f"Instruct: {COMPITO}\nQuery:{domanda}"


def cerca(client: QdrantClient, testo: str) -> list[tuple[str, str, float]]:
    """Primi TOP_K risultati: (id annuncio, concetto, punteggio)."""
    vettore = ollama.embed(model=MODELLO_EMBEDDING, input=testo).embeddings[0]
    risposta = client.query_points(collection_name=COLLEZIONE, query=vettore, limit=TOP_K, with_payload=True)
    return [(p.payload["id_annuncio"], p.payload["concetto_id"], p.score) for p in risposta.points]


def main() -> None:
    client = QdrantClient(url=URL_QDRANT)
    ollama.embed(model=MODELLO_EMBEDDING, input="riscaldamento")  # carica il modello prima del confronto

    totali = {"senza": 0, "con": 0}
    for domanda, atteso in DOMANDE:
        print(f"\n{domanda!r}  (atteso {atteso})")
        # stessa domanda, una sola differenza: il testo che diventa vettore
        for nome, testo in (("senza", domanda), ("con", con_istruzione(domanda))):
            risultati = cerca(client, testo)
            giusti = sum(concetto == atteso for _, concetto, _ in risultati)
            totali[nome] += giusti
            elenco = "  ".join(f"{'✓' if c == atteso else '✗'}{i} {s:.3f}" for i, c, s in risultati)
            print(f"  {nome:<5} {giusti}/4  {elenco}")

    print(f"\nTotale giusti: senza istruzione {totali['senza']}/16, con istruzione {totali['con']}/16")


if __name__ == "__main__":
    main()