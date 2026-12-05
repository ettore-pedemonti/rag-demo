"""RAG: recupero degli annunci e costruzione del prompt.

Senza --modello stampa il prompt; --modello qwen risponde con il modello locale;
--modello claude con l'API di Anthropic.
"""

import argparse
import time

import anthropic
import ollama
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from rag_demo.istruzione import con_istruzione  # adottata: recall@5 da 0,66 a 0,71 nel benchmark del recupero

# Costanti ripetute da search.py e index.py: limite noto, da raccogliere in config.py.
URL_QDRANT = "http://127.0.0.1:6333"
COLLEZIONE = "annunci"
MODELLO_EMBEDDING = "qwen3-embedding:0.6b"
TOP_K = 5
MODELLO_LOCALE = "qwen3.6:35b"
NUM_CTX = 8192  # esplicito: senza, Ollama sceglie il contesto in base alla VRAM (262144 token su questo portatile)
MODELLO_CLAUDE = "claude-haiku-5-5"
MAX_TOKEN_RISPOSTA = 1024  # obbligatorio nell'API di Anthropic; la regola 6 chiede al massimo 5 frasi

# Parte fissa del prompt (messaggio di sistema): identica per ogni domanda,
# così la cache del prefisso di Ollama la riusa. In inglese: lingua neutra
# rispetto alle quattro degli annunci.
ISTRUZIONI = """You are the search assistant of a second-hand marketplace.
You receive listings found by a search engine and a question from a user.

Rules:
1. Use only the information in the listings. Never invent products, prices, conditions or other details.
2. The search engine always returns the closest listings, even when none is suitable: check each listing against the request.
3. If no listing satisfies the request, say so clearly; you may mention the closest listing only as an alternative.
4. Cite every listing you mention with its id in square brackets, for example [C001-it].
5. Listings can be in Italian, Spanish, German or English: a listing in another language is still a valid result.
6. Write the entire answer in the language of the text inside <question>, even when these instructions and the listings are in other languages; translate any detail you take from a listing. Use at most 5 sentences."""

def costruisci_filtro(lingua: str | None, categoria: str | None, prezzo_max: int | None) -> models.Filter | None:
    """Filtri sul payload, come in search.py: None se non ce n'è nessuno."""
    condizioni = []
    if lingua:
        condizioni.append(models.FieldCondition(key="lingua", match=models.MatchValue(value=lingua)))
    if categoria:
        condizioni.append(models.FieldCondition(key="categoria", match=models.MatchValue(value=categoria)))
    if prezzo_max is not None:
        condizioni.append(models.FieldCondition(key="prezzo", range=models.Range(lte=prezzo_max)))
    return models.Filter(must=condizioni) if condizioni else None


def recupera(client: QdrantClient, domanda: str, filtro: models.Filter | None, k: int = TOP_K) -> list[dict]:
    """Recupero: embedding della domanda e i k annunci più vicini (payload)."""
    risposta = ollama.embed(model=MODELLO_EMBEDDING, input=con_istruzione(domanda))
    vettore = risposta.embeddings[0]
    risultati = client.query_points(
        collection_name=COLLEZIONE, query=vettore, query_filter=filtro,
        limit=k, with_payload=True,
    )
    return [punto.payload for punto in risultati.points]


def formatta_annuncio(a: dict) -> str:
    """Un annuncio dentro tag XML: metadati come attributi, testo dentro."""
    return (
        f'<listing id="{a["id_annuncio"]}" language="{a["lingua"]}" '
        f'category="{a["categoria"]}" price="{a["prezzo"]} EUR" city="{a["citta"]}">\n'
        f'{a["titolo"]}\n{a["descrizione"]}\n</listing>'
    )


def costruisci_prompt(domanda: str, annunci: list[dict]) -> tuple[str, str]:
    """Restituisce (sistema, utente): gli annunci prima, la domanda in fondo."""
    blocco = "\n".join(formatta_annuncio(a) for a in annunci)
    utente = f"<listings>\n{blocco}\n</listings>\n\n<question>{domanda}</question>"
    return ISTRUZIONI, utente


def genera_ollama(sistema: str, utente: str) -> tuple[str, float, float, ollama.ChatResponse]:
    """Generazione con il modello locale: risposta in streaming e tempi."""
    messaggi = [
        {"role": "system", "content": sistema},  # parte fissa: cache del prefisso
        {"role": "user", "content": utente},  # annunci e domanda
    ]
    inizio = time.perf_counter()
    primo_token = None  # istante del primo pezzo di testo
    pezzi = []
    finale = None  # l'ultimo pezzo (done=True) porta i tempi di Ollama
    for pezzo in ollama.chat(
        model=MODELLO_LOCALE, messages=messaggi, stream=True, think=False,
        options={"temperature": 0, "num_ctx": NUM_CTX},
    ):
        if pezzo.message.content:
            if primo_token is None:
                primo_token = time.perf_counter()
            print(pezzo.message.content, end="", flush=True)  # il testo appare mentre arriva
            pezzi.append(pezzo.message.content)
        if pezzo.done:
            finale = pezzo
    fine = time.perf_counter()
    print()
    ms_primo = (primo_token - inizio) * 1000 if primo_token else float("nan")
    ms_totale = (fine - inizio) * 1000
    return "".join(pezzi), ms_primo, ms_totale, finale


def stampa_tempi_ollama(ms_primo: float, ms_totale: float, f: ollama.ChatResponse) -> None:
    """Tempi misurati da noi e tempi riportati da Ollama (nanosecondi)."""
    print(f"\nTempo al primo token: {ms_primo:.0f} ms | totale: {ms_totale:.0f} ms")
    print(f"Ollama: caricamento {f.load_duration / 1e6:.0f} ms | "
          f"prompt {f.prompt_eval_count} token in {f.prompt_eval_duration / 1e6:.0f} ms | "
          f"risposta {f.eval_count} token in {f.eval_duration / 1e6:.0f} ms "
          f"= {f.eval_count / (f.eval_duration / 1e9):.1f} token/s")


def genera_claude(sistema: str, utente: str, client: anthropic.Anthropic | None = None) -> tuple[str, float, float, anthropic.types.Message]:
    """Generazione con Claude: stesso prompt, risposta in streaming e tempi."""
    client = client or anthropic.Anthropic()  # un client passato da fuori riusa la connessione    
    inizio = time.perf_counter()
    primo_token = None
    pezzi = []
    with client.messages.stream(
        model=MODELLO_CLAUDE,
        max_tokens=MAX_TOKEN_RISPOSTA,
        system=sistema,  # parte fissa: parametro a parte, non un messaggio
        messages=[{"role": "user", "content": utente}],  # annunci e domanda
        thinking={"type": "disabled"},  # come think=False su qwen3.6
        output_config={"effort": "low"},  # la documentazione lo consiglia per la latenza
        # niente temperature: l'API 2026-10-21 la rifiuta (errore 400)
    ) as stream:
        for testo in stream.text_stream:  # pezzi di testo appena arrivano
            if primo_token is None:
                primo_token = time.perf_counter()
            print(testo, end="", flush=True)
            pezzi.append(testo)
        finale = stream.get_final_message()  # messaggio completo, con i token usati
    fine = time.perf_counter()
    print()
    ms_primo = (primo_token - inizio) * 1000 if primo_token else float("nan")
    ms_totale = (fine - inizio) * 1000
    return "".join(pezzi), ms_primo, ms_totale, finale


def stampa_tempi_claude(ms_primo: float, ms_totale: float, m: anthropic.types.Message) -> None:
    """Tempi misurati da noi e token riportati dall'API."""
    ms_generazione = ms_totale - ms_primo
    print(f"\nTempo al primo token: {ms_primo:.0f} ms | totale: {ms_totale:.0f} ms")
    print(f"API: prompt {m.usage.input_tokens} token | risposta {m.usage.output_tokens} token "
          f"in {ms_generazione:.0f} ms dopo il primo = "
          f"{m.usage.output_tokens / (ms_generazione / 1000):.1f} token/s (stima, rete compresa) "
          f"| stop: {m.stop_reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG sugli annunci: recupero e prompt")
    parser.add_argument("domanda")
    parser.add_argument("--lingua")
    parser.add_argument("--categoria")
    parser.add_argument("--prezzo-max", type=int)
    parser.add_argument("--modello", choices=["qwen", "claude"],
                        help="senza: stampa solo il prompt")
    args = parser.parse_args()
    load_dotenv()  # da qui in poi ANTHROPIC_API_KEY è nelle variabili d'ambiente

    client = QdrantClient(url=URL_QDRANT)
    filtro = costruisci_filtro(args.lingua, args.categoria, args.prezzo_max)

    inizio = time.perf_counter()
    annunci = recupera(client, args.domanda, filtro)
    ms_recupero = (time.perf_counter() - inizio) * 1000

    sistema, utente = costruisci_prompt(args.domanda, annunci)

    print(f"Recupero: {len(annunci)} annunci in {ms_recupero:.1f} ms: "
          + ", ".join(a["id_annuncio"] for a in annunci))

    if args.modello == "qwen":
        print(f"\n=== RISPOSTA DI {MODELLO_LOCALE} ===")
        _, ms_primo, ms_totale, finale = genera_ollama(sistema, utente)
        stampa_tempi_ollama(ms_primo, ms_totale, finale)
        return

    if args.modello == "claude":
        print(f"\n=== RISPOSTA DI {MODELLO_CLAUDE} ===")
        _, ms_primo, ms_totale, finale = genera_claude(sistema, utente)
        stampa_tempi_claude(ms_primo, ms_totale, finale)
        return

    print("\n=== MESSAGGIO DI SISTEMA (parte fissa) ===")
    print(sistema)
    print("\n=== MESSAGGIO UTENTE (parte variabile) ===")
    print(utente)
    print(f"\nCaratteri: sistema {len(sistema)}, utente {len(utente)}")


if __name__ == "__main__":
    main()