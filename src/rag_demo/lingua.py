"""Stima della lingua di un testo contando le stopword tipiche di ciascuna lingua.

Usata dalla verifica degli annunci per segnalare testi scritti in una lingua
diversa da quella dichiarata, senza chiamare un modello.
"""

import re

# Stopword: parole frequentissime e tipiche di ciascuna lingua.
# Escluse quelle presenti in più lingue (es. "con", "una", "in", "del", "lo").
STOPWORD = {
    "it": {"il", "gli", "della", "delle", "per", "che", "è", "sono", "molto",
           "non", "anche", "nel", "alla", "ed"},
    "es": {"el", "los", "las", "por", "para", "que", "es", "está", "muy", "y",
           "sin", "pero", "también"},
    "de": {"der", "die", "das", "und", "ist", "mit", "nicht", "ein", "eine", "für",
           "sehr", "auf", "zu", "im", "von"},
    "en": {"the", "and", "is", "with", "for", "very", "of", "to", "it", "my",
           "this", "has", "but"},
}


def lingua_stimata(testo: str) -> str:
    """Stima la lingua contando le stopword di ciascuna lingua presenti nel testo."""
    parole = re.findall(r"\w+", testo.lower())  # \w+ = sequenze di lettere e cifre
    punteggi = {lingua: sum(p in insieme for p in parole)
                for lingua, insieme in STOPWORD.items()}
    migliore = max(punteggi, key=punteggi.get)
    return migliore if punteggi[migliore] > 0 else "?"
