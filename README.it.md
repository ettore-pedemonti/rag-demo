# rag-demo

Ricerca semantica e RAG su 1000 annunci sintetici di un marketplace in quattro lingue, con un benchmark della qualità del recupero e della latenza: un modello locale (Ollama) contro l'API di Claude.

**Cos'è:** un progetto didattico, costruito in pochi giorni con l'aiuto dell'AI (Claude in chat, Cursor nell'editor), per misurare i componenti di un sistema RAG invece di darli per scontati. Non è un sistema di produzione. Le decisioni principali (metodo di recupero, istruzione per le domande, prompt del dataset) vengono da misure, e sono riportate anche le cose che non hanno funzionato.

*English version: [README.md](README.md).*

## Pipeline

| Passo | Modulo | Cosa fa |
|---|---|---|
| Dataset | `dataset.py`, `verifica_*.py` | 250 concetti × 4 lingue (it, es, de, en) = 1000 annunci, scritti da un LLM locale con output strutturato e un controllo sulla lingua, poi verificati da script. Il concetto dietro ogni annuncio è la ground truth per la valutazione. |
| Embedding | `embed.py` | `qwen3-embedding:0.6b` con Ollama, 1024 dimensioni, solo titolo e descrizione. |
| Indice | `index.py` | Collezione Qdrant (coseno), indici sul payload per lingua, categoria e prezzo. |
| Recupero | `search.py`, `bm25.py`, `ibrida.py`, `istruzione.py` | Ricerca vettoriale con filtri sul payload, BM25, ricerca ibrida con Reciprocal Rank Fusion, istruzione per le domande del modello di embedding. |
| RAG | `rag.py` | I primi 5 annunci in un prompt con regole di grounding; risposta in streaming da `qwen3.6:35b` (locale) o da Claude Haiku 5.5 (API). |
| Benchmark | `bench_recupero.py`, `bench_generazione.py`, `grafici.py` | recall@5 di cinque varianti del recupero; tempo al primo token, tempo totale e token al secondo dei due modelli; controlli automatici sulla lingua e sulle citazioni delle risposte. |

## Risultati

Misurati su 20 domande di test scritte partendo dalle descrizioni dei concetti (non dal testo degli annunci), ognuna con un concetto "gemello" facile da confondere; 9 sono in spagnolo, tedesco o inglese. Ogni domanda ha 4 annunci giusti, uno per lingua.

### Recupero

![recall@5 per metodo di recupero](results/recupero_recall.png)

| Metodo | recall@5 (20 domande) | solo le 16 domande nuove |
|---|---|---|
| vettoriale + istruzione | **0,71** | 0,69 |
| vettoriale | 0,66 | 0,62 |
| ibrida (vettoriale + BM25, RRF) | 0,51 | 0,44 |
| ibrida + istruzione | 0,47 | 0,42 |
| BM25 | 0,33 | 0,30 |

- **Qui la ricerca ibrida ha peggiorato il recupero.** BM25 cerca parole identiche, quindi su un catalogo in quattro lingue trova quasi solo l'annuncio scritto nella lingua della domanda; con pesi uguali la fusione porta dentro quel rumore. Per questo dataset l'ibrida è stata scartata.
- **L'istruzione per le domande ha aiutato** (6 domande migliorate, 2 peggiorate). Su 20 domande è una tendenza, non una prova.
- **Gli annunci in tedesco sono i più difficili da trovare.** Con la sola ricerca vettoriale l'annuncio giusto entra nei primi 5 nel 40% delle domande per il tedesco, contro il 95% per lo spagnolo, il 70% per l'italiano e il 60% per l'inglese (le domande sono in maggioranza in italiano).
- Latenza del recupero a caldo: p50 circa 30 ms, p95 circa 40 ms.

### Generazione

![latenza dei due modelli](results/generazione_latenza.png)

Stesso prompt ai due modelli, 20 domande × 2 passaggi, a caldo.

| | qwen3.6:35b (locale) | Claude Haiku 5.5 (API) |
|---|---|---|
| tempo al primo token | circa 1,1 s; circa 0,18 s quando il prompt è già nella cache di Ollama | p50 0,53 s, p95 0,88 s |
| risposta completa | p50 4,1 s, p95 5,2 s | p50 1,5 s, p95 2,3 s |
| velocità di generazione | circa 33 token/s | circa 243 token/s (stima, rete compresa) |
| risposte nella lingua della domanda | 36/40 | 36/40 |
| citazioni che puntano a un annuncio recuperato | 120/120 | 152/152 |

- **Il grounding ha retto.** Con un filtro sul prezzo che esclude tutti gli annunci adatti, entrambi i modelli dicono che nessun annuncio va bene, invece di presentare uno smartphone rotto come risposta.
- **I controlli automatici non hanno visto un difetto del dataset.** L'annuncio `C188-de` nasce dal concetto "box pieghevole per neonato", ma il testo tedesco descrive un passeggino pieghevole. Sulla domanda del passeggino entrambi i modelli lo citano, correttamente rispetto al testo ricevuto. È emerso solo leggendo le risposte; per quell'annuncio anche la ground truth per concetto è sbagliata. Accanto ai controlli automatici serve una revisione umana a campione o un modello giudice.
- **Gli errori di lingua sono sistematici**, sempre sulle stesse domande: il modello locale ha risposto in inglese a due delle tre domande in tedesco; Claude ha risposto in italiano a una domanda spagnola di due parole e in inglese a una domanda italiana. In un prodotto reale l'interfaccia conosce la lingua dell'utente e dovrebbe passarla nel prompt.

## Limiti

- 20 domande di test (80 annunci giusti in tutto): bastano per differenze grandi, non per quelle piccole. Il guadagno con l'istruzione (da 0,66 a 0,71) vale circa 4 annunci; il calo con la ricerca ibrida (da 0,66 a 0,51) circa 12.
- Annunci sintetici, scritti da un LLM; prezzi tutti in euro.
- I numeri vengono da un portatile e da un utente alla volta. Un server con il batching (per esempio vLLM) cambia il quadro; il metodo di misura resta valido.
- I conteggi di token non sono confrontabili fra modelli (tokenizer diversi).
- Le costanti sono ripetute in più moduli invece di stare in un solo file di configurazione.
- L'API di Claude non accetta più `temperature`, quindi le sue risposte cambiano da un'esecuzione all'altra; il modello locale gira a temperature 0.

## Lavorare con l'AI

- `.cursor/rules/progetto.mdc`: regole di progetto per l'agente di programmazione, scritte prima del codice.
- [`DIARIO_AI.md`](DIARIO_AI.md): per ogni blocco, cosa è stato chiesto all'AI, cosa è stato corretto, come è stato verificato il risultato.
- Ogni modifica fatta da un agente è stata letta con `git diff` prima del commit.

## Come si lancia

Requisiti: Python 3.12 con [uv](https://docs.astral.sh/uv/), Ollama con `qwen3-embedding:0.6b` e `qwen3.6:35b`, Qdrant in ascolto su `127.0.0.1:6333` e, per la parte con Claude, una `ANTHROPIC_API_KEY` in un file `.env`.

```bash
uv sync
uv run python -m rag_demo.embed              # embedding dei 1000 annunci (non versionati)
uv run python -m rag_demo.index              # collezione Qdrant e caricamento
uv run python -m rag_demo.rag "smartphone usato in buono stato" --modello qwen
uv run python -m rag_demo.rag "smartphone usato in buono stato" --modello claude
uv run python -m rag_demo.bench_recupero     # benchmark del recupero
uv run python -m rag_demo.bench_generazione  # benchmark della generazione
uv run python -m rag_demo.grafici            # grafici in results/
```

Il dataset è già in `data/`; `dataset.py` lo rigenera in circa 27 minuti sull'hardware qui sotto.

## Hardware e versioni

HP ZBook Ultra G1a (AMD Strix Halo, Radeon 8060S, 128 GB di memoria unificata), Ubuntu 26.04, Ollama 0.40 con backend Vulkan, Qdrant 1.20 in Docker, SDK anthropic 2.16, qdrant-client 1.20, dicembre 2026. Modello locale nel benchmark: `qwen3.6:35b`, quantizzazione Q4_K_M, thinking disattivato, temperature 0.
