"""Crea la collezione Qdrant 'annunci', gli indici sul payload e carica i 1000 annunci."""

import json
import time

import numpy as np
from qdrant_client import QdrantClient, models

URL_QDRANT = "http://127.0.0.1:6333"  # il container Docker, raggiungibile solo da questo PC
COLLEZIONE = "annunci"
DIMENSIONE = 1024                     # lunghezza dei vettori di qwen3-embedding:0.6b
FILE_VETTORI = "data/embedding.npz"
FILE_ANNUNCI = "data/annunci.jsonl"
CAMPI_PAYLOAD = ["concetto_id", "lingua", "categoria", "titolo", "descrizione", "prezzo", "citta"]

INDICI = {
    "lingua": models.PayloadSchemaType.KEYWORD,     # filtro "uguale a" su un testo
    "categoria": models.PayloadSchemaType.KEYWORD,  # filtro "uguale a" su un testo
    "prezzo": models.PayloadSchemaType.INTEGER,     # nel file è int; serve per gli intervalli
}


def crea_collezione(client: QdrantClient) -> None:
    """Crea la collezione da zero; se esiste già, prima la cancella."""
    if client.collection_exists(COLLEZIONE):
        client.delete_collection(COLLEZIONE)
        print(f"Collezione '{COLLEZIONE}' esistente: cancellata")
    client.create_collection(
        collection_name=COLLEZIONE,
        vectors_config=models.VectorParams(
            size=DIMENSIONE,
            distance=models.Distance.COSINE,
        ),
    )
    print(f"Collezione '{COLLEZIONE}' creata")


def crea_indici(client: QdrantClient) -> None:
    """Crea gli indici sul payload per i campi che useremo nei filtri (prima dei dati)."""
    for campo, tipo in INDICI.items():
        client.create_payload_index(
            collection_name=COLLEZIONE,
            field_name=campo,
            field_schema=tipo,
        )                                             # wait=True di default: ritorna a indice pronto
        print(f"Indice su '{campo}': {tipo.value}")


def leggi_vettori() -> tuple[list[str], np.ndarray, str]:
    """Legge id, vettori e nome del modello da embedding.npz e controlla la forma."""
    dati = np.load(FILE_VETTORI)
    ids = [str(x) for x in dati["ids"]]               # nello stesso ordine dei vettori
    vettori = dati["vettori"]
    modello = str(dati["modello"])
    if vettori.shape != (len(ids), DIMENSIONE):       # un vettore per id, 1024 numeri ciascuno
        raise ValueError(f"Forma dei vettori {vettori.shape}, attesa ({len(ids)}, {DIMENSIONE})")
    return ids, vettori, modello


def leggi_annunci() -> dict[str, dict]:
    """Legge annunci.jsonl in un dizionario: id dell'annuncio -> annuncio."""
    annunci = {}
    with open(FILE_ANNUNCI, encoding="utf-8") as f:
        for riga in f:
            annuncio = json.loads(riga)
            annunci[annuncio["id"]] = annuncio        # abbinamento per id, non per posizione
    return annunci


def costruisci_punti(ids: list[str], vettori: np.ndarray, annunci: dict[str, dict]) -> list[models.PointStruct]:
    """Abbina ogni vettore al suo annuncio e prepara i punti per Qdrant, con controlli fail fast."""
    if len(annunci) != len(ids):                      # i due file devono avere lo stesso numero di annunci
        raise ValueError(f"{len(annunci)} annunci nel .jsonl ma {len(ids)} vettori nel .npz")
    punti = []
    for posizione, id_annuncio in enumerate(ids):
        annuncio = annunci[id_annuncio]               # KeyError se l'id non esiste nel .jsonl: ci si ferma
        if type(annuncio["prezzo"]) is not int:       # controllo del tipo su tutte le righe, non solo la prima
            raise ValueError(f"{id_annuncio}: prezzo {annuncio['prezzo']!r} non intero")
        payload = {"id_annuncio": id_annuncio}        # id originale; "id_annuncio" per non confonderlo con l'id del punto
        payload.update({campo: annuncio[campo] for campo in CAMPI_PAYLOAD})  # i 7 campi utili, niente tracciabilità
        punti.append(models.PointStruct(
            id=posizione,                             # id del punto: intero, come vuole Qdrant
            vector=vettori[posizione].tolist(),       # da float32 di numpy a numeri Python
            payload=payload,
        ))
    return punti


def carica_punti(client: QdrantClient, punti: list[models.PointStruct]) -> float:
    """Carica i punti a lotti e restituisce i secondi impiegati."""
    inizio = time.perf_counter()
    client.upload_points(
        collection_name=COLLEZIONE,
        points=punti,
        batch_size=256,                               # 4 richieste da 256 punti invece di 1000 richieste
        wait=True,                                    # aspetta la scrittura (il predefinito è False)
    )
    return time.perf_counter() - inizio


def main() -> None:
    client = QdrantClient(url=URL_QDRANT)
    crea_collezione(client)
    crea_indici(client)
    ids, vettori, modello = leggi_vettori()
    print(f"Vettori letti: {vettori.shape}, modello {modello}")
    annunci = leggi_annunci()
    punti = costruisci_punti(ids, vettori, annunci)
    secondi = carica_punti(client, punti)
    print(f"Caricati {len(punti)} punti in {secondi:.2f} s")

    info = client.get_collection(COLLEZIONE)          # verifiche: tutto riletto dal server
    print("stato:", info.status)
    print("punti:", info.points_count)
    print("conteggio esatto:", client.count(collection_name=COLLEZIONE, exact=True).count)
    print("vettori nell'indice HNSW:", info.indexed_vectors_count)  # risponde a: l'HNSW è stato costruito?
    for campo, indice in info.payload_schema.items(): # ora ogni indice dovrebbe coprire 1000 punti
        print("indice:", campo, indice.data_type.value, indice.points)
    punto = client.retrieve(collection_name=COLLEZIONE, ids=[0])[0]
    print("punto 0:", punto.payload)


if __name__ == "__main__":
    main()
