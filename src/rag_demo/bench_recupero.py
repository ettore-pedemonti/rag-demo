"""Benchmark del recupero sulle domande di test.

Per ogni domanda e ogni metodo: annunci giusti fra i primi 5 (recall@5),
annunci del concetto "gemello", lingue degli annunci giusti trovati, latenza.
I risultati vanno in results/ (CSV), per i grafici.
"""

import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

# Funzioni importate, non ricopiate: una sola fonte di verità.
from rag_demo.bm25 import cerca as cerca_bm25
from rag_demo.bm25 import costruisci_indice, leggi_annunci
from rag_demo.ibrida import CANDIDATI, URL_QDRANT, cerca_vettoriale, fondi_rrf
from rag_demo.istruzione import con_istruzione

PERCORSO_DOMANDE = Path("data/domande_test.jsonl")
CARTELLA_RISULTATI = Path("results")
TOP_K = 5         # recall@5
RIPETIZIONI = 5   # misure di latenza per ogni coppia domanda-metodo
LINGUE = ["it", "es", "de", "en"]


def leggi_domande() -> list[dict]:
    """Una domanda di test per riga, con il concetto atteso."""
    with PERCORSO_DOMANDE.open(encoding="utf-8") as f:
        return [json.loads(riga) for riga in f if riga.strip()]


def crea_metodi(client: QdrantClient, bm25, annunci: list[dict]) -> dict:
    """Ogni metodo è una funzione: testo della domanda -> id dei primi TOP_K annunci, in ordine."""

    def ids_bm25(domanda: str, n: int) -> list[str]:
        return [a["id"] for a, _ in cerca_bm25(bm25, annunci, domanda, k=n)]

    def ibrida(testo_vettoriale: str, domanda: str) -> list[str]:
        # l'istruzione, se c'è, riguarda solo l'embedding: BM25 riceve sempre la domanda pura
        vett = cerca_vettoriale(client, testo_vettoriale, CANDIDATI)
        bm = ids_bm25(domanda, CANDIDATI)
        return [i for i, _ in fondi_rrf([vett, bm])[:TOP_K]]

    return {
        "vettoriale": lambda d: cerca_vettoriale(client, d, TOP_K),
        "istruzione": lambda d: cerca_vettoriale(client, con_istruzione(d), TOP_K),
        "bm25": lambda d: ids_bm25(d, TOP_K),
        "ibrida": lambda d: ibrida(d, d),
        "ibrida+istr": lambda d: ibrida(con_istruzione(d), d),
    }


def concetto(id_annuncio: str) -> str:
    return id_annuncio.split("-")[0]  # "C001-de" -> "C001"


def lingua(id_annuncio: str) -> str:
    return id_annuncio.split("-")[1]  # "C001-de" -> "de"


def main() -> None:
    domande = leggi_domande()
    annunci = leggi_annunci()
    bm25 = costruisci_indice(annunci)
    client = QdrantClient(url=URL_QDRANT)
    metodi = crea_metodi(client, bm25, annunci)

    cerca_vettoriale(client, "riscaldamento", 1)  # carica il modello di embedding: niente cold start nelle misure

    righe = []
    tempi = {nome: [] for nome in metodi}
    print(f"{'':4} {'lingua':6} {'tipo':17} " + " ".join(f"{n:>11}" for n in metodi))
    for d in domande:
        giusti_per_metodo = []
        for nome, cerca in metodi.items():
            misure = []
            for _ in range(RIPETIZIONI):
                t0 = time.perf_counter()
                ids = cerca(d["domanda"])
                misure.append((time.perf_counter() - t0) * 1000)
            tempi[nome] += misure
            giusti = sum(concetto(i) == d["concetto"] for i in ids)
            gemelli = sum(concetto(i) == d["gemello"] for i in ids) if d["gemello"] else 0
            giusti_per_metodo.append(giusti)
            righe.append({
                "id": d["id"], "lingua_domanda": d["lingua"], "tipo": d["tipo"],
                "gia_usata": d["gia_usata"], "metodo": nome, "giusti": giusti, "gemelli": gemelli,
                "lingue_trovate": " ".join(sorted(lingua(i) for i in ids if concetto(i) == d["concetto"])),
                "ms_mediana": round(statistics.median(misure), 2), "primi5": " ".join(ids),
            })
        segno = "*" if d["gia_usata"] else " "
        print(f"{d['id']}{segno} {d['lingua']:6} {d['tipo']:17} " + " ".join(f"{g:>9}/4" for g in giusti_per_metodo))

    # --- riepilogo ---
    def media(filtro) -> float:
        valori = [r["giusti"] / 4 for r in righe if filtro(r)]
        return sum(valori) / len(valori) if valori else float("nan")

    print("\nrecall@5 (media su tutte le domande; fra parentesi: solo le 16 nuove, * = già usate nelle prove iniziali)")
    for nome in metodi:
        tutte = media(lambda r: r["metodo"] == nome)
        nuove = media(lambda r: r["metodo"] == nome and not r["gia_usata"])
        gemelli = sum(r["gemelli"] for r in righe if r["metodo"] == nome)
        print(f"  {nome:<12} {tutte:.3f}  ({nuove:.3f})   annunci 'gemelli' nei primi 5: {gemelli}")

    print("\nrecall@5 per lingua della DOMANDA")
    print("  " + " " * 12 + " ".join(f"{l:>6}" for l in LINGUE))
    for nome in metodi:
        valori = [media(lambda r: r["metodo"] == nome and r["lingua_domanda"] == l) for l in LINGUE]
        print(f"  {nome:<12}" + " ".join(f"{v:6.2f}" for v in valori))

    print("\nQuota di domande in cui l'annuncio giusto in quella LINGUA è nei primi 5")
    print("  " + " " * 12 + " ".join(f"{l:>6}" for l in LINGUE))
    for nome in metodi:
        mie = [r for r in righe if r["metodo"] == nome]
        quote = [sum(l in r["lingue_trovate"].split() for r in mie) / len(mie) for l in LINGUE]
        print(f"  {nome:<12}" + " ".join(f"{q:6.2f}" for q in quote))

    print(f"\nLatenza del recupero a caldo ({len(domande)} domande x {RIPETIZIONI} ripetizioni)")
    for nome, ms in tempi.items():
        p50, p95 = np.percentile(ms, [50, 95])
        print(f"  {nome:<12} p50 {p50:7.2f} ms   p95 {p95:7.2f} ms")

    # --- salvataggio ---
    CARTELLA_RISULTATI.mkdir(exist_ok=True)
    with (CARTELLA_RISULTATI / "recupero.csv").open("w", newline="", encoding="utf-8") as f:
        scrittore = csv.DictWriter(f, fieldnames=list(righe[0]))
        scrittore.writeheader()
        scrittore.writerows(righe)
    with (CARTELLA_RISULTATI / "recupero_tempi.csv").open("w", newline="", encoding="utf-8") as f:
        scrittore = csv.writer(f)
        scrittore.writerow(["metodo", "ms"])
        for nome, ms in tempi.items():
            scrittore.writerows([nome, round(m, 3)] for m in ms)
    print(f"\nSalvati: {CARTELLA_RISULTATI / 'recupero.csv'}, {CARTELLA_RISULTATI / 'recupero_tempi.csv'}")


if __name__ == "__main__":
    main()