# rag-demo

Semantic search and RAG over 1,000 synthetic marketplace listings in four languages, with a benchmark of retrieval quality and of latency: a local model (Ollama) against the Claude API.

**What this is:** a learning project, built in a few days with AI assistance (Claude in chat, Cursor in the editor), to measure the moving parts of a RAG system instead of assuming them. It is not a production system. The main decisions (retrieval method, query instruction, dataset prompt) come from measurements, and the things that did not work are reported too.

*Versione italiana: [README.it.md](README.it.md). Code comments, file names and the AI diary are in Italian.*

## Pipeline

| Step | Module | What it does |
|---|---|---|
| Dataset | `dataset.py`, `verifica_*.py` | 250 item concepts × 4 languages (it, es, de, en) = 1,000 listings, written by a local LLM with structured output and a language guardrail, then checked by scripts. The concept behind each listing is the ground truth for evaluation. |
| Embedding | `embed.py` | `qwen3-embedding:0.6b` through Ollama, 1024 dimensions, title + description only. |
| Index | `index.py` | Qdrant collection (cosine), payload indexes on language, category and price. |
| Retrieval | `search.py`, `bm25.py`, `ibrida.py`, `istruzione.py` | Vector search with payload filters, BM25, hybrid search with Reciprocal Rank Fusion, query instruction for the embedding model. |
| RAG | `rag.py` | Top-5 listings in a grounded prompt; streamed answer from `qwen3.6:35b` (local) or Claude Haiku 5.5 (API). |
| Benchmark | `bench_recupero.py`, `bench_generazione.py`, `grafici.py` | recall@5 for five retrieval variants; time to first token, total time and tokens per second for the two models; automatic checks on answer language and citations. |

## Results

Measured on 20 test questions written from the concept descriptions (not from the listing text), each with a "twin" concept that is easy to confuse; 9 of them are in Spanish, German or English. Each question has 4 correct listings, one per language.

### Retrieval

![recall@5 by retrieval method](results/recupero_recall.png)

| Method | recall@5 (20 questions) | 16 new questions only |
|---|---|---|
| vector + query instruction | **0.71** | 0.69 |
| vector | 0.66 | 0.62 |
| hybrid (vector + BM25, RRF) | 0.51 | 0.44 |
| hybrid + instruction | 0.47 | 0.42 |
| BM25 | 0.33 | 0.30 |

- **Hybrid search made retrieval worse here.** BM25 matches identical words, so on a four-language catalogue it finds almost only the listing written in the language of the question; with equal weights, the fusion lets that noise in. Hybrid search was dropped for this dataset.
- **The query instruction helped** (6 questions improved, 2 got worse). On 20 questions this is a trend, not a proof.
- **German listings are the hardest to retrieve.** With plain vector search the correct listing enters the top 5 in 40% of questions for German, against 95% for Spanish, 70% for Italian and 60% for English (most questions are in Italian).
- Warm retrieval latency: p50 about 30 ms, p95 about 40 ms.

### Generation

![latency of the two models](results/generazione_latenza.png)

Same prompt to both models, 20 questions × 2 passes, warm.

| | qwen3.6:35b (local) | Claude Haiku 5.5 (API) |
|---|---|---|
| time to first token | about 1.1 s; about 0.18 s when the prompt is already in Ollama's cache | p50 0.53 s, p95 0.88 s |
| full answer | p50 4.1 s, p95 5.2 s | p50 1.5 s, p95 2.3 s |
| generation speed | about 33 tokens/s | about 243 tokens/s (estimate, network included) |
| answers in the language of the question | 36/40 | 36/40 |
| citations pointing to a retrieved listing | 120/120 | 152/152 |

- **Grounding held.** With a price filter that excludes every suitable listing, both models say that nothing fits instead of presenting a broken phone as the answer.
- **The automatic checks did not see a dataset defect.** Listing `C188-de` comes from the concept "foldable playpen for babies", but its German text describes a foldable stroller. On the stroller question both models cite it, correctly for the text they received. It came out only by reading the answers; for that listing the concept-based ground truth is wrong too. Automatic checks need a human sample or a judge model next to them.
- **Language errors are systematic**, always on the same questions: the local model answered in English to two of the three German questions; Claude answered in Italian to a two-word Spanish question and in English to an Italian one. In a real product the interface knows the user's language and should pass it in the prompt.

## Limits

- 20 test questions (80 correct listings in total): enough for large differences, not for small ones. The gain from the query instruction (0.66 to 0.71) is about 4 listings; the drop with hybrid search (0.66 to 0.51) is about 12.
- Synthetic listings, written by an LLM; all prices in euro.
- Numbers come from one laptop and one user at a time. A server with batching (for example vLLM) changes the picture; the measuring method carries over.
- Token counts are not comparable across models (different tokenizers).
- Constants are repeated across modules instead of living in one config file.
- The Claude API no longer accepts `temperature`, so its answers vary between runs; the local model runs at temperature 0.

## Working with AI

- `.cursor/rules/progetto.mdc`: project rules for the coding agent, written before the code.
- [`DIARIO_AI.md`](DIARIO_AI.md): for each block, what was asked to the AI, what had to be corrected, how the result was verified (in Italian).
- Every change made by an agent was read with `git diff` before being committed.

## Run it

Requirements: Python 3.12 with [uv](https://docs.astral.sh/uv/), Ollama with `qwen3-embedding:0.6b` and `qwen3.6:35b`, Qdrant listening on `127.0.0.1:6333`, and an `ANTHROPIC_API_KEY` in a `.env` file for the Claude part.

```bash
uv sync
uv run python -m rag_demo.embed              # embeddings of the 1,000 listings (not versioned)
uv run python -m rag_demo.index              # Qdrant collection and upload
uv run python -m rag_demo.rag "smartphone usato in buono stato" --modello qwen
uv run python -m rag_demo.rag "smartphone usato in buono stato" --modello claude
uv run python -m rag_demo.bench_recupero     # retrieval benchmark
uv run python -m rag_demo.bench_generazione  # generation benchmark
uv run python -m rag_demo.grafici            # charts in results/
```

The dataset is already in `data/`; `dataset.py` regenerates it in about 27 minutes on the hardware below.

## Hardware and versions

HP ZBook Ultra G1a (AMD Strix Halo, Radeon 8060S, 128 GB unified memory), Ubuntu 26.04, Ollama 0.40 on the Vulkan backend, Qdrant 1.20 in Docker, anthropic SDK 2.16, qdrant-client 1.20, December 2026. Local model in the benchmark: `qwen3.6:35b`, Q4_K_M quantization, thinking off, temperature 0.
