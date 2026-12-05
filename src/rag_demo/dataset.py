"""Genera gli annunci multilingua a partire da data/concetti.json.

Per ogni concetto scrive un annuncio in 4 lingue con il modello locale (Ollama),
usando l'output strutturato (il modello risponde con un JSON che rispetta uno schema)
e un guardrail sulla lingua: se il testo risulta in un'altra lingua, si riprova.
Si lancia con: uv run python -m rag_demo.dataset --limite 3
"""

import argparse
import json
import random
import time
from pathlib import Path

import ollama

from rag_demo.lingua import lingua_stimata

RADICE = Path(__file__).resolve().parents[2]
FILE_CONCETTI = RADICE / "data" / "concetti.json"
FILE_ANNUNCI = RADICE / "data" / "annunci.jsonl"

MODELLO = "qwen3.6:35b"
VERSIONE_PROMPT = 3  # v3: chiavi dello schema in inglese + istruzione finale nella lingua di destinazione
MAX_TENTATIVI = 3

# Lingue: codice → (nome della lingua per il prompt, in inglese; città reali del paese;
# istruzione finale nella lingua di destinazione).
LINGUE = {
    "it": ("Italian", ["Milano", "Roma", "Torino", "Napoli", "Bologna", "Firenze", "Genova", "Verona"], "Scrivi titolo e descrizione in italiano."),
    "es": ("Spanish (español)", ["Madrid", "Barcelona", "Valencia", "Sevilla", "Zaragoza", "Málaga", "Bilbao", "Murcia"], "Escribe el título y la descripción en español."),
    "de": ("German (Deutsch)", ["Berlin", "Hamburg", "München", "Köln", "Frankfurt am Main", "Stuttgart", "Düsseldorf", "Leipzig"], "Schreibe Titel und Beschreibung auf Deutsch."),
    "en": ("British English", ["London", "Manchester", "Birmingham", "Leeds", "Glasgow", "Liverpool", "Bristol", "Edinburgh"], "Write the title and the description in British English."),
}

# Schema JSON che il modello è obbligato a rispettare (output strutturato di Ollama).
# Il modello scrive solo i testi: prezzo e città li decide il codice.
SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "description": {"type": "string"},
    },
    "required": ["title", "description"],
}

# Parte fissa del prompt, in inglese: lingua neutra rispetto alle 4 di destinazione.
# Identica per tutte le richieste, così Ollama la riusa dalla cache del prefisso.
ISTRUZIONI = (
    "You are a private seller posting a used item on a classified ads website. "
    "Write a short title (max 80 characters) and a description of 2-4 sentences "
    "with realistic details: condition, age of the item, reason for selling. "
    "Do not include price, city or contact details. "
    "The item is described in Italian only as a reference: write the ad entirely "
    "in the requested output language, with no words in any other language. "
    "Reply only with the requested JSON."
)


def chiedi_al_modello(concetto: dict, nome_lingua: str, istruzione_lingua: str, seed: int) -> dict:
    """Una singola richiesta al modello: restituisce titolo e descrizione."""
    richiesta = (
        f"Output language: {nome_lingua}.\n"
        f"Item (Italian reference): {concetto['descrizione']} "
        f"(category: {concetto['categoria']}).\n"
        f"Write the title and the description entirely in {nome_lingua}.\n"
        f"{istruzione_lingua}"
    )
    risposta = ollama.chat(
        model=MODELLO,
        messages=[
            {"role": "system", "content": ISTRUZIONI},  # fissa → in cache
            {"role": "user", "content": richiesta},      # variabile
        ],
        format=SCHEMA,
        think=False,
        options={"temperature": 0.7, "seed": seed},
    )
    return json.loads(risposta.message.content)  # lo schema garantisce il formato JSON


def genera_annuncio(concetto: dict, lingua: str, rng: random.Random) -> dict:
    """Genera l'annuncio con un guardrail sulla lingua: genera, valida, riprova."""
    nome_lingua, citta, istruzione_lingua = LINGUE[lingua]
    # Prezzo e città scelti prima dei tentativi: non dipendono da quanti tentativi servono.
    prezzo = rng.randint(concetto["prezzo_min"], concetto["prezzo_max"])
    citta_scelta = rng.choice(citta)

    inizio = time.perf_counter()
    for tentativo in range(1, MAX_TENTATIVI + 1):
        testi = chiedi_al_modello(
            concetto, nome_lingua, istruzione_lingua, seed=rng.randint(0, 2**31)
        )
        stimata = lingua_stimata(testi["title"] + " " + testi["description"])
        # "?" = l'euristica non sa decidere: lo accettiamo, per non riprovare a vuoto.
        lingua_ok = stimata in (lingua, "?")
        if lingua_ok:
            break
    durata = time.perf_counter() - inizio

    return {
        "id": f"{concetto['id']}-{lingua}",
        "concetto_id": concetto["id"],
        "lingua": lingua,
        "categoria": concetto["categoria"],
        "titolo": testi["title"].strip(),
        "descrizione": testi["description"].strip(),
        "prezzo": prezzo,
        "citta": citta_scelta,
        "lingua_ok": lingua_ok,
        "tentativi": tentativo,
        "versione_prompt": VERSIONE_PROMPT,
        "secondi_generazione": round(durata, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera gli annunci multilingua.")
    parser.add_argument("--limite", type=int, default=None,
                        help="numero massimo di annunci nuovi da generare (per le prove)")
    args = parser.parse_args()

    concetti = json.loads(FILE_CONCETTI.read_text(encoding="utf-8"))

    # Ripresa: se il file esiste già, salta gli annunci generati in un'esecuzione precedente.
    fatti: set[str] = set()
    if FILE_ANNUNCI.exists():
        with FILE_ANNUNCI.open(encoding="utf-8") as f:
            fatti = {json.loads(riga)["id"] for riga in f if riga.strip()}

    da_fare = [(c, l) for c in concetti for l in LINGUE if f"{c['id']}-{l}" not in fatti]
    if args.limite is not None:
        da_fare = da_fare[: args.limite]
    print(f"Già presenti: {len(fatti)} — da generare ora: {len(da_fare)}")

    inizio_totale = time.perf_counter()
    with FILE_ANNUNCI.open("a", encoding="utf-8") as f:
        for n, (concetto, lingua) in enumerate(da_fare, start=1):
            # Stesso id → stesse scelte casuali, in qualunque ordine si generi.
            rng = random.Random(f"{concetto['id']}-{lingua}")
            annuncio = genera_annuncio(concetto, lingua, rng)
            # ensure_ascii=False mantiene leggibili accenti e caratteri come ä, ñ, è.
            f.write(json.dumps(annuncio, ensure_ascii=False) + "\n")
            f.flush()  # subito su disco: un'interruzione non fa perdere niente
            print(f"[{n}/{len(da_fare)}] {annuncio['id']} {annuncio['secondi_generazione']}s "
                  f"tentativi={annuncio['tentativi']} — {annuncio['titolo']}")

    print(f"Fatto in {time.perf_counter() - inizio_totale:.1f} s")


if __name__ == "__main__":
    main()