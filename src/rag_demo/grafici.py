"""Due grafici dai CSV dei benchmark (nessuna nuova misura).

results/recupero_recall.png     recall@5 per metodo di recupero
results/generazione_latenza.png tempi dei due modelli, ogni misura un punto
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # disegna su file, senza finestra
import matplotlib.pyplot as plt
import numpy as np

CARTELLA = Path("results")
NOMI = {"vettoriale": "vettoriale", "istruzione": "vettoriale + istruzione", "bm25": "BM25",
        "ibrida": "ibrida (RRF)", "ibrida+istr": "ibrida + istruzione"}

# Blu e arancio: distinguibili anche con le forme comuni di daltonismo
BLU, ARANCIO = "#257de0", "#f47230"
TESTO, TESTO_2, GRIGLIA = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "text.color": TESTO, "axes.labelcolor": TESTO_2,
    "xtick.color": TESTO_2, "ytick.color": TESTO, "axes.edgecolor": GRIGLIA,
})


def leggi(nome: str) -> list[dict]:
    with (CARTELLA / nome).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def assi_puliti(ax, griglia: str) -> None:
    """Griglia sottile e solo sull'asse dei valori; niente bordi superflui."""
    for lato in ("top", "right", "left"):
        ax.spines[lato].set_visible(False)
    ax.grid(axis=griglia, color=GRIGLIA, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def grafico_recall() -> None:
    righe = leggi("recupero.csv")
    metodi = list(dict.fromkeys(r["metodo"] for r in righe))  # ordine del benchmark

    def recall(metodo: str, solo_nuove: bool) -> float:
        valori = [int(r["giusti"]) / 4 for r in righe
                  if r["metodo"] == metodo and (not solo_nuove or r["gia_usata"] == "False")]
        return sum(valori) / len(valori)

    tutte = {m: recall(m, False) for m in metodi}
    nuove = {m: recall(m, True) for m in metodi}
    metodi.sort(key=lambda m: tutte[m])  # il migliore in alto

    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    y = np.arange(len(metodi))
    spessore = 0.32
    for scarto, valori, colore, nome in ((spessore / 2 + 0.02, tutte, BLU, "tutte le 20 domande"),
                                         (-spessore / 2 - 0.02, nuove, ARANCIO, "solo le 16 nuove")):
        barre = ax.barh(y + scarto, [valori[m] for m in metodi], height=spessore, color=colore, label=nome)
        ax.bar_label(barre, labels=[f"{valori[m]:.2f}" for m in metodi], padding=4, fontsize=9, color=TESTO)
    ax.set_yticks(y, [NOMI[m] for m in metodi])
    ax.set_xlim(0, 1)
    ax.set_xlabel("recall@5 (annunci giusti fra i primi 5 ÷ 4, media sulle domande)")
    ax.set_title("Recupero: quale metodo trova più annunci giusti", loc="left", fontsize=12, color=TESTO)
    assi_puliti(ax, "x")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(CARTELLA / "recupero_recall.png")
    print(f"Salvato: {CARTELLA / 'recupero_recall.png'}")


def grafico_latenza() -> None:
    righe = leggi("generazione.csv")
    modelli = (("qwen", "qwen3.6 locale", BLU), ("claude", "Claude Haiku 5.5", ARANCIO))
    misure = (("ms_primo", "Tempo al primo token"), ("ms_totale", "Risposta completa"))

    fig, assi = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)  # due grafici, ognuno con la sua scala
    generatore = np.random.default_rng(0)  # piccolo spostamento verticale dei punti, riproducibile
    for ax, (campo, titolo) in zip(assi, misure):
        for i, (chiave, nome, colore) in enumerate(modelli):
            valori = np.array([float(r[campo]) for r in righe if r["modello"] == chiave])
            ax.scatter(valori / 1000, i + generatore.uniform(-0.15, 0.15, len(valori)),
                       s=36, color=colore, alpha=0.75, edgecolors="white", linewidths=1)
            p50, p95 = np.percentile(valori, [50, 95])
            ax.vlines(p50 / 1000, i - 0.3, i + 0.3, color=TESTO, linewidth=2)
            ax.annotate(f"p50 {p50 / 1000:.2f} s · p95 {p95 / 1000:.2f} s", (p50 / 1000, i + 0.32),
                        fontsize=8.5, color=TESTO, ha="center", va="bottom")
            veloci = valori[valori < 500] if campo == "ms_primo" and chiave == "qwen" else []
            if len(veloci):  # il gruppo di risposte con il prompt già in cache
                ax.annotate(f"{len(veloci)} risposte con il prompt\ngià in cache di Ollama", (np.median(veloci) / 1000, i + 0.22),
                            fontsize=8, color=TESTO_2, ha="center", va="bottom")
        ax.set_yticks(range(len(modelli)), [nome for _, nome, _ in modelli])
        ax.set_ylim(-0.6, len(modelli) - 0.2)
        ax.set_xlim(left=0)
        ax.set_xlabel("secondi")
        ax.set_title(titolo, loc="left", fontsize=11, color=TESTO)
        assi_puliti(ax, "x")
    fig.suptitle("Generazione a caldo: stesso prompt, 20 domande × 2 passaggi (ogni punto è una risposta)", x=0.01, ha="left",
                 fontsize=12, color=TESTO)
    fig.tight_layout()
    fig.savefig(CARTELLA / "generazione_latenza.png")
    print(f"Salvato: {CARTELLA / 'generazione_latenza.png'}")


def main() -> None:
    grafico_recall()
    grafico_latenza()


if __name__ == "__main__":
    main()