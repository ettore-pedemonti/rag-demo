"""Verifica automatica di data/annunci.jsonl, generato dal modello locale.

Errori bloccanti: quantità, id, campi, coerenza con i concetti.
Avvisi di qualità: lingua del testo, lunghezza del titolo.
Si lancia con: uv run python -m rag_demo.verifica_annunci
"""

import json
import statistics
import sys
from collections import Counter

# Costanti importate da dataset.py: una sola fonte di verità, niente copie.
from rag_demo.dataset import FILE_ANNUNCI, FILE_CONCETTI, LINGUE
from rag_demo.lingua import lingua_stimata


def main() -> None:
    concetti = {c["id"]: c for c in json.loads(FILE_CONCETTI.read_text(encoding="utf-8"))}
    with FILE_ANNUNCI.open(encoding="utf-8") as f:
        annunci = [json.loads(riga) for riga in f if riga.strip()]

    errori: list[str] = []
    avvisi: list[str] = []

    # 1. Quantità e unicità degli id.
    if len(annunci) != 1000:
        errori.append(f"Attesi 1000 annunci, trovati {len(annunci)}")
    doppi = [i for i, n in Counter(a["id"] for a in annunci).items() if n > 1]
    if doppi:
        errori.append(f"Id duplicati: {doppi[:10]}")

    # 2. Ogni concetto deve avere un annuncio per ciascuna delle 4 lingue.
    lingue_per_concetto: dict[str, set[str]] = {}
    for a in annunci:
        lingue_per_concetto.setdefault(a["concetto_id"], set()).add(a["lingua"])
    for cid in concetti:
        mancanti = set(LINGUE) - lingue_per_concetto.get(cid, set())
        if mancanti:
            errori.append(f"{cid}: mancano le lingue {sorted(mancanti)}")

    # 3. Campi e coerenza con il concetto di partenza.
    for a in annunci:
        c = concetti.get(a["concetto_id"])
        if c is None:
            errori.append(f"{a['id']}: concetto inesistente")
            continue
        if not a["titolo"] or not a["descrizione"]:
            errori.append(f"{a['id']}: titolo o descrizione vuoti")
        if a["categoria"] != c["categoria"]:
            errori.append(f"{a['id']}: categoria diversa da quella del concetto")
        if not c["prezzo_min"] <= a["prezzo"] <= c["prezzo_max"]:
            errori.append(f"{a['id']}: prezzo {a['prezzo']} fuori dalla fascia del concetto")
        if a["citta"] not in LINGUE[a["lingua"]][1]:
            errori.append(f"{a['id']}: città {a['citta']!r} non del paese giusto")

        # 4. Qualità (avvisi, non bloccanti): lingua del testo e lunghezza del titolo.
        stimata = lingua_stimata(a["titolo"] + " " + a["descrizione"])
        if stimata != a["lingua"]:
            avvisi.append(f"{a['id']}: lingua stimata {stimata!r} invece di {a['lingua']!r}")
        if len(a["titolo"]) > 80:
            avvisi.append(f"{a['id']}: titolo di {len(a['titolo'])} caratteri (>80)")

    # 5. Tempi di generazione: media, p50 (mediana) e p95.
    tempi = [a["secondi_generazione"] for a in annunci]
    percentili = statistics.quantiles(tempi, n=100)  # 99 punti: indice 49 = p50, 94 = p95
    print(f"Annunci: {len(annunci)} — per lingua: {dict(Counter(a['lingua'] for a in annunci))}")
    print(f"Tempo per annuncio: media {statistics.mean(tempi):.2f}s, "
          f"p50 {percentili[49]:.2f}s, p95 {percentili[94]:.2f}s, "
          f"totale {sum(tempi) / 60:.1f} min")

    print(f"\nAvvisi di qualità: {len(avvisi)}")
    for avviso in avvisi[:20]:
        print(" -", avviso)
    if errori:
        print(f"\n❌ {len(errori)} errori:")
        for errore in errori[:20]:
            print(" -", errore)
        sys.exit(1)
    print("\n✅ Nessun errore bloccante.")


if __name__ == "__main__":
    main()