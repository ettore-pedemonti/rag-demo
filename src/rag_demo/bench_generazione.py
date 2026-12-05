"""Benchmark della generazione, qwen3.6 locale contro Claude Haiku 5.5.

Per ogni domanda di test: recupero (vettoriale + istruzione) fatto una volta, stesso prompt
ai due modelli; si misurano tempo al primo token, tempo totale, velocità, e si controllano
la lingua della risposta e le citazioni. Risultati in results/generazione.csv.
"""

import contextlib
import csv
import io
import re
from collections.abc import Callable
from pathlib import Path

import anthropic
import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient

# Funzioni già scritte e provate: il benchmark misura esattamente il codice di rag.py.
from rag_demo.bench_recupero import leggi_domande
from rag_demo.lingua import lingua_stimata
from rag_demo.rag import URL_QDRANT, costruisci_prompt, genera_claude, genera_ollama, recupera

CARTELLA_RISULTATI = Path("results")
PASSAGGI = 2  # ogni domanda due volte per modello (40 misure); mai la stessa domanda due volte di seguito
CITAZIONE = re.compile(r"\[(C\d{3}-[a-z]{2})\]")  # es. [C001-it]
MODELLI = ("qwen", "claude")


def in_silenzio[T](funzione: Callable[..., T], *argomenti: object) -> T:
    """Chiama una funzione di rag.py senza stampare il testo che arriva in streaming."""
    with contextlib.redirect_stdout(io.StringIO()):
        return funzione(*argomenti)


def controlla(testo: str, lingua_domanda: str, annunci: list[dict]) -> dict:
    """Lingua della risposta e citazioni: verifiche automatiche, non a occhio."""
    citati = CITAZIONE.findall(testo)
    recuperati = {a["id_annuncio"] for a in annunci}
    # le citazioni si tolgono prima di stimare la lingua: "[C001-it]" contiene "it", stopword inglese
    lingua = lingua_stimata(CITAZIONE.sub(" ", testo))
    return {
        "lingua_risposta": lingua,
        "lingua_ok": lingua == lingua_domanda,
        "citati": len(citati),
        "citati_validi": sum(c in recuperati for c in citati),  # id che esistono fra gli annunci ricevuti
    }


def main() -> None:
    load_dotenv()
    domande = leggi_domande()
    qdrant = QdrantClient(url=URL_QDRANT)
    claude = anthropic.Anthropic()  # un solo client per tutto il benchmark: la connessione si riusa

    # 1. recupero una volta per domanda: i due modelli ricevono esattamente lo stesso prompt
    prompt = {}
    for d in domande:
        annunci = recupera(qdrant, d["domanda"], None)
        prompt[d["id"]] = (annunci, *costruisci_prompt(d["domanda"], annunci))

    # 2. riscaldamento, escluso dalle misure: carica qwen3.6 e apre la connessione con l'API.
    #    Prompt diverso da tutte le domande, così non mette in cache un prompt che misureremo.
    sistema, utente = costruisci_prompt("riscaldamento", [])
    in_silenzio(genera_ollama, sistema, utente)
    in_silenzio(genera_claude, sistema, utente, claude)

    # 3. le misure
    righe = []
    for passaggio in range(1, PASSAGGI + 1):
        for d in domande:
            annunci, sistema, utente = prompt[d["id"]]
            for modello in MODELLI:
                if modello == "qwen":
                    testo, ms_primo, ms_totale, f = in_silenzio(genera_ollama, sistema, utente)
                    token_in, token_out = f.prompt_eval_count, f.eval_count
                    token_s = f.eval_count / (f.eval_duration / 1e9)  # tempo di generazione misurato da Ollama
                else:
                    testo, ms_primo, ms_totale, m = in_silenzio(genera_claude, sistema, utente, claude)
                    token_in, token_out = m.usage.input_tokens, m.usage.output_tokens
                    token_s = token_out / ((ms_totale - ms_primo) / 1000)  # stima: rete compresa
                esito = controlla(testo, d["lingua"], annunci)
                righe.append({
                    "passaggio": passaggio, "id": d["id"], "lingua_domanda": d["lingua"], "modello": modello,
                    "ms_primo": round(ms_primo, 1), "ms_totale": round(ms_totale, 1),
                    "token_in": token_in, "token_out": token_out, "token_s": round(token_s, 1),
                    **esito, "risposta": testo,
                })
                print(f"{passaggio} {d['id']} {modello:6} primo {ms_primo:6.0f} ms  totale {ms_totale:6.0f} ms  "
                      f"{token_s:6.1f} token/s  lingua {esito['lingua_risposta']} "
                      f"{'✓' if esito['lingua_ok'] else '✗'}  citazioni valide {esito['citati_validi']}/{esito['citati']}")

    # 4. riepilogo per modello
    print(f"\nRiepilogo ({len(domande)} domande x {PASSAGGI} passaggi per modello, a caldo)")
    print(f"  {'':8} {'primo token p50/p95':>22} {'totale p50/p95':>18} {'token/s p50':>12} "
          f"{'token in':>9} {'token out':>10} {'lingua ok':>10} {'citazioni valide':>17}")
    for modello in MODELLI:
        mie = [r for r in righe if r["modello"] == modello]
        primo = np.nanpercentile([r["ms_primo"] for r in mie], [50, 95])
        totale = np.nanpercentile([r["ms_totale"] for r in mie], [50, 95])
        velocita = np.nanpercentile([r["token_s"] for r in mie], 50)
        lingua_ok = sum(r["lingua_ok"] for r in mie)
        citati = sum(r["citati"] for r in mie)
        validi = sum(r["citati_validi"] for r in mie)
        print(f"  {modello:8} {primo[0]:9.0f} / {primo[1]:6.0f} ms {totale[0]:7.0f} / {totale[1]:6.0f} ms "
              f"{velocita:12.1f} {np.mean([r['token_in'] for r in mie]):9.0f} "
              f"{np.mean([r['token_out'] for r in mie]):10.0f} {lingua_ok:>6}/{len(mie)} {validi:>11}/{citati}")

    CARTELLA_RISULTATI.mkdir(exist_ok=True)
    with (CARTELLA_RISULTATI / "generazione.csv").open("w", newline="", encoding="utf-8") as f:
        scrittore = csv.DictWriter(f, fieldnames=list(righe[0]))
        scrittore.writeheader()
        scrittore.writerows(righe)
    print(f"\nSalvato: {CARTELLA_RISULTATI / 'generazione.csv'} (con il testo delle risposte)")


if __name__ == "__main__":
    main()