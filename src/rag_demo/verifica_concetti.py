"""Verifica automatica di data/concetti.json, generato dall'agente di Cursor.

Controlla che il file rispetti la specifica chiesta all'AI, invece di fidarsi a occhio.
Si lancia con: uv run python -m rag_demo.verifica_concetti
"""

import json
import sys
from collections import Counter
from pathlib import Path

# Percorso del file: da src/rag_demo/ risaliamo di due livelli alla radice del progetto.
FILE_CONCETTI = Path(__file__).resolve().parents[2] / "data" / "concetti.json"

CATEGORIE_ATTESE = {
    "Elettronica", "Informatica", "Casa e arredamento", "Elettrodomestici",
    "Sport e bici", "Abbigliamento e accessori", "Motori", "Bambini",
    "Libri musica e hobby", "Giardino e fai da te",
}


def verifica(concetti: list[dict]) -> list[str]:
    """Restituisce l'elenco degli errori trovati (vuoto se il file è corretto)."""
    errori: list[str] = []

    # 1. Quantità: la specifica chiedeva esattamente 250 concetti.
    if len(concetti) != 250:
        errori.append(f"Attesi 250 concetti, trovati {len(concetti)}")

    # 2. Id in sequenza: C001, C002, ... nell'ordine del file.
    for posizione, concetto in enumerate(concetti, start=1):
        atteso = f"C{posizione:03d}"
        if concetto.get("id") != atteso:
            errori.append(f"Posizione {posizione}: id {concetto.get('id')!r}, atteso {atteso!r}")

    # 3. Categorie: solo quelle previste, 25 ciascuna.
    conteggio = Counter(c.get("categoria") for c in concetti)
    for categoria, quanti in conteggio.items():
        if categoria not in CATEGORIE_ATTESE:
            errori.append(f"Categoria non prevista: {categoria!r}")
        elif quanti != 25:
            errori.append(f"Categoria {categoria!r}: {quanti} concetti invece di 25")
    for mancante in CATEGORIE_ATTESE - set(conteggio):
        errori.append(f"Categoria mancante: {mancante!r}")

    # 4. Descrizioni: niente duplicati (ignorando maiuscole e spazi), 3-8 parole.
    normalizzate = Counter(c.get("descrizione", "").strip().lower() for c in concetti)
    for descrizione, quante in normalizzate.items():
        if quante > 1:
            errori.append(f"Descrizione duplicata {quante} volte: {descrizione!r}")
    for c in concetti:
        parole = len(c.get("descrizione", "").split())
        if not 3 <= parole <= 8:
            errori.append(f"{c.get('id')}: descrizione di {parole} parole")

    # 5. Prezzi: interi positivi, con il minimo minore del massimo.
    for c in concetti:
        p_min, p_max = c.get("prezzo_min"), c.get("prezzo_max")
        if not (isinstance(p_min, int) and isinstance(p_max, int)):
            errori.append(f"{c.get('id')}: prezzi non interi ({p_min!r}, {p_max!r})")
        elif not 0 < p_min < p_max:
            errori.append(f"{c.get('id')}: prezzi incoerenti ({p_min}, {p_max})")

    return errori


def main() -> None:
    # json.loads si ferma con un errore se il file non è JSON valido: è già il primo controllo.
    concetti = json.loads(FILE_CONCETTI.read_text(encoding="utf-8"))
    errori = verifica(concetti)

    print(f"Concetti letti: {len(concetti)}")
    print("Per categoria:", dict(Counter(c.get("categoria") for c in concetti)))
    if errori:
        print(f"\n❌ {len(errori)} errori:")
        for errore in errori:
            print(" -", errore)
        sys.exit(1)  # codice di uscita diverso da 0 = verifica fallita
    print("\n✅ Nessun errore: il file rispetta la specifica.")


if __name__ == "__main__":
    main()