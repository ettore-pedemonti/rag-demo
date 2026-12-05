"""BM25 su 7 titoli reali del dataset, per vedere come ragiona la ricerca per parole."""

import re   # espressioni regolari: servono a dividere il testo in parole
import sys  # per leggere la domanda dalla riga di comando

from rank_bm25 import BM25Okapi  # la variante classica di BM25

# 7 titoli reali del dataset (id annuncio, titolo)
DOCUMENTI = [
    ("C001-it", "Smartphone Usato Funzionante - Ottimo Stato"),
    ("C001-es", "Smartphone Funcionando Perfectamente"),
    ("C001-en", "Fully Functional Used Smartphone"),
    ("C002-it", "Smartphone con display rotto, funzionante"),
    ("C015-it", "Orologio Smartwatch Sportivo Usato"),
    ("C161-en", "Used Car Battery - Good Condition"),
    ("C162-it", "Caricabatterie auto portatile universale"),
]


def tokenizza(testo: str) -> list[str]:
    """Minuscole e solo sequenze di lettere/cifre: 'Usato,' e 'usato' diventano la stessa parola."""
    return re.findall(r"\w+", testo.lower())


def main() -> None:
    # domanda dalla riga di comando; senza argomenti, quella dell'esempio
    domanda = sys.argv[1] if len(sys.argv) > 1 else "smartphone usato in buono stato"

    # 1. il corpus diviso in parole: rank-bm25 non lo fa da sé
    corpus = [tokenizza(titolo) for _, titolo in DOCUMENTI]

    # 2. indice BM25: conta, per ogni parola, in quanti documenti compare
    bm25 = BM25Okapi(corpus)

    # 3. la domanda va divisa con la STESSA funzione dei documenti
    parole = tokenizza(domanda)
    print(f"Domanda: {domanda!r} -> parole: {parole}\n")

    # 4. peso di ogni parola della domanda (IDF): più è rara, più pesa
    print("IDF delle parole della domanda (0 = parola assente dal corpus):")
    for p in parole:
        print(f"  {p:<12} {bm25.idf.get(p, 0.0):.3f}")

    # 5. un punteggio per ogni documento, nello stesso ordine di DOCUMENTI
    punteggi = bm25.get_scores(parole)

    # 6. posizioni dei documenti ordinate dal punteggio più alto al più basso
    print("\nClassifica BM25:")
    ordine = sorted(range(len(DOCUMENTI)), key=lambda i: punteggi[i], reverse=True)
    for pos, i in enumerate(ordine, start=1):
        id_annuncio, titolo = DOCUMENTI[i]
        print(f"  {pos}. {punteggi[i]:6.3f}  {id_annuncio}  {titolo}")


if __name__ == "__main__":
    main()