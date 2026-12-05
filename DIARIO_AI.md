# Diario dell'uso dell'AI — rag-demo

Per ogni blocco: cosa ho chiesto all'AI, cosa ho dovuto correggere,
come ho verificato il risultato.

## Blocco 0 — Avvio (03/12/2026)

**Chiesto all'AI (Claude in chat, poi Cursor con Grok 4.7):**
- proporre opzioni per il piano della demo e per i modelli locali (la scelta fra le opzioni è mia);
- preparare l'ambiente (Docker, Ollama, Qdrant, uv);
- scrivere le regole Cursor del progetto.

**Corretto:**
- Monitor GPU: il primo strumento proposto (radeontop) non riconosceva
  il chip (UNKNOWN_CHIP) → sostituito con amdgpu_top.
- Backend: Ollama di default usava ROCm invece di Vulkan, come scoperto
  leggendo i log → forzato Vulkan con un override di systemd.
- Python di sistema 3.14 → venv con Python 3.12, per evitare pacchetti
  senza versioni precompilate.
- Primo test della regola Cursor falsato dal file aperto nell'editor →
  ripetuto con il file chiuso e una chat nuova.

**Verificato con:**
- log di Ollama: `inference compute library=Vulkan`, 77,9 GiB disponibili;
- amdgpu_top: VRAM occupata per 30,8 GB su 32 con il modello caricato;
- `ollama run --verbose` con qwen3.6:35b e un prompt corto: 14,3 s a freddo contro 0,9 s a caldo, 60-72 token/s (nel benchmark del RAG, blocco 5, circa 33);
- domanda di controllo all'agente la cui risposta stava solo nella regola.


## Blocco 1 — Dataset multilingua (03/12/2026)

**Chiesto all'AI:**
- Cursor: aggiornare la regola per il layout `src/rag_demo/`;
- Cursor: generare 250 concetti (10 categorie × 25) in `data/concetti.json`;
- Cursor: refactoring del controllo della lingua nel modulo `lingua.py`;
- Cursor: modifiche della versione 3 di `dataset.py`;
- modello locale (qwen3.6:35b): generare 1000 annunci in 4 lingue con output strutturato.

**Corretto:**
- Lingua sbagliata in circa il 6% degli annunci della v1 (58 avvisi): causa nel
  prompt e nelle chiavi JSON in italiano. La v2 (istruzioni in inglese + retry)
  non bastava, perché l'errore era sistematico e riprovare non lo correggeva.
  La v3 (chiavi in inglese + istruzione nella lingua di destinazione) ha risolto.
- Refactoring dell'agente: import inutilizzato (`STOPWORD`) trovato leggendo
  il codice, anche se il test passava.
- Commento di `VERSIONE_PROMPT`: l'agente ha cancellato la storia delle versioni
  invece di aggiungere la nuova.
- Processo: da questo blocco, commit prima di ogni modifica dell'agente, così il `git diff` mostra solo quella modifica.

**Verificato con:**
- `verifica_concetti.py`: 250 concetti, 25 per categoria, nessun duplicato;
- `verifica_annunci.py`: 1000 annunci, 250 per lingua, 0 errori bloccanti;
  avvisi sulla lingua da 58 (v1) a 3 (v3), 0 retry necessari;
- test di regressione dopo il refactoring (stesso numero di avvisi);
- lettura con `git diff` di ogni modifica fatta dall'agente.

**Limiti noti:** parole attaccate (smentite nel blocco 4) e qualche termine inventato nei testi; euristica
della lingua indecisa su alcuni testi italiani; prezzi tutti in euro;
ablazione delle due correzioni del prompt non eseguita.


## Blocco 2 — Embedding (03/12/2026)

**Chiesto all'AI:** Claude (chat): lo script di prova su 4 frasi e lo script
che calcola gli embedding di tutti gli annunci.

**Verificato con:**
- previsione scritta prima dell'esperimento sulle 4 frasi, poi confronto con i
  numeri (bici it ↔ bici es 0,84 la più alta; bici ↔ lavatrice 0,34 la più bassa);
- dimensione dei vettori (1024) e norme tutte uguali a 1 (vettori normalizzati);
- tempi misurati dopo il riscaldamento del modello.

**Risultati:** 1000 annunci in 18,8 s (53 al secondo); batch da 32: p50 601 ms,
p95 652 ms.

**Osservazione:** la domanda in italiano è risultata più vicina all'annuncio
spagnolo che a quello italiano: conta la formulazione, non la lingua.

## Blocco 3 — Qdrant, ricerca vettoriale, filtri, BM25 e ricerca ibrida (03/12/2026)

**Cosa ho chiesto all'AI (Claude in chat)**
- Verificare le API prima del codice: qdrant-client 1.20.0, ollama 0.6.4, rank-bm25 0.2.2, formato dell'istruzione di Qwen3-Embedding, formula della Reciprocal Rank Fusion. Ogni pezzo di codice provato prima dall'AI in un ambiente pulito con dati finti.
- Codice: `index.py` (collezione, indici sul payload, caricamento), `search.py` (ricerca con filtri), `prova_bm25.py` e `bm25.py` (BM25), `ibrida.py` (fusione RRF), `istruzione.py` (domande con e senza istruzione).

**Cosa ho dovuto correggere o ho scoperto**
- API cambiate rispetto agli esempi diffusi: `recreate_collection` è deprecato (uso `collection_exists` + `create_collection`), il vecchio `search` non esiste più (uso `query_points`), `upload_points` ha `wait=False` di default (serve `wait=True` per contare subito i punti).
- Ipotesi smentite dai dati: "il tedesco funziona peggio" (l'annuncio tedesco era 6° per 0,002); "l'annuncio tedesco è scritto male" (il testo era corretto); "con BM25 'batteria' porta su batterie e caricabatterie" (porta su oggetti che nominano la batteria).
- Ricerca ibrida e istruzione per le domande non migliorano in generale: su poche domande una vinta, una persa, una pari. Decisione rimandata al benchmark.
- Limite noto: costanti ripetute in più file (`MODELLO_EMBEDDING`, `URL_QDRANT`, `PERCORSO_ANNUNCI`), da raccogliere in un `config.py`.

**Come ho verificato**
- Rileggendo dal server invece di fidarmi delle chiamate: configurazione della collezione, indici sul payload, conteggio dei punti, `indexed_vectors_count` (0: niente HNSW, ricerca esatta).
- Con la ground truth: annunci giusti nei primi 5 per ogni domanda, confrontando vettoriale, BM25, ibrida, con e senza istruzione.
- Ricalcolando a mano i punteggi di BM25 (IDF e correzione per la lunghezza) e della RRF: tornano con l'output.


## Blocco 4 — RAG: prompt, risposta di qwen3.6 e di Claude (04/12/2026)

**Cosa ho chiesto all'AI (Claude in chat)**
- Verificare le API prima del codice: anthropic 2.17.0 e poi la versione installata 2.16.0, ollama 0.6.4 (generazione in streaming), documentazione di Anthropic su modelli, effort, posizione dei documenti nel prompt. Codice provato prima in un ambiente pulito, con un server finto per l'API.
- Codice: `rag.py` (recupero, prompt, risposta in streaming di qwen3.6 e di Claude Haiku 5.5).

**Cosa ho dovuto correggere o ho scoperto**
- L'SDK anthropic 2.x usa l'API 2026-10-21, che rifiuta `temperature`: "temperature 0" vale solo per il modello locale; le risposte di Claude cambiano a ogni chiamata.
- Le "parole attaccate" che avevo annotato come difetto del dataset (blocchi 1-3) non esistono: erano un artefatto del copia-incolla dal terminale. Verificato con `grep` sui file veri; da allora gli output si salvano su file.
- Con temperature 0 qwen3.6 ha dato una risposta diversa a freddo e identica in tre esecuzioni a caldo: probabile effetto dei calcoli fatti da zero o dalla cache.
- Claude ha risposto in inglese a una domanda in italiano e ha copiato parole spagnole: regola sulla lingua riscritta (prompt v2), lingua corretta in 4 risposte su 4; le parole copiate restano un limite.

**Come ho verificato**
- Prompt stampato e letto prima di chiamare un modello.
- Prova di grounding: con un filtro sul prezzo che esclude gli annunci giusti, entrambi i modelli dicono che nessun annuncio è adatto.
- Risposte salvate su file e confrontate con `diff`; tempi letti da Ollama e misurati con `perf_counter`.

## Blocco 5 — Benchmark (04/12/2026)

**Cosa ho chiesto all'AI (Claude in chat)**
- 20 domande di test scritte dalle descrizioni dei concetti (non dal testo degli annunci), ognuna con un concetto "gemello", 9 in spagnolo, tedesco e inglese; riviste da me.
- `bench_recupero.py` (recall@5 di 5 metodi, latenza p50/p95), `bench_generazione.py` (qwen3.6 contro Claude Haiku 5.5, 40 risposte ciascuno, controllo automatico di lingua e citazioni), `grafici.py`. Il codice importa le funzioni dei blocchi 3 e 4 invece di ricopiarle; provato prima dall'AI con modelli finti e con i 1000 annunci veri.

**Cosa ho dovuto correggere o ho scoperto**
- La ricerca ibrida peggiora il recupero (recall@5 0,51 contro 0,66): su un catalogo in 4 lingue BM25 trova solo l'annuncio nella lingua della domanda. Scartata; vince vettoriale + istruzione (0,71, tendenza su 20 domande).
- Gli annunci in tedesco entrano nei primi 5 nel 40% dei casi, quelli in spagnolo nel 95%: l'ipotesi "il tedesco funziona peggio", scartata nel blocco 3 su un caso solo, torna valida su 20 domande.
- `genera_claude` creava una connessione nuova a ogni chiamata: il confronto penalizzava Claude. Ora il client si riusa.
- Incollando una modifica, una riga di codice è finita dentro un commento: trovato leggendo il `git diff`.
- Il controllo atteso di un `grep -c` dato dall'AI era sbagliato (6 invece di 5).
- Lingua sbagliata 4 volte su 40 per ciascun modello, sempre sulle stesse domande; verificato leggendo le risposte. Le citazioni sono tutte valide, ma una risposta presentava un box per neonati come passeggino: "id valido" non vuol dire "risposta giusta". (Conclusione corretta il 05/12: vedi sotto.)

**Come ho verificato**
- Ground truth dai concetti; recall@5 anche sulle sole domande nuove; risposte sospette lette una per una; grafici con ogni misura visibile.

## Pulizia prima della pubblicazione (05/12/2026)

**Trovato rileggendo il repository:** l'agente non aveva rispettato due regole del progetto (type hints assenti in `rag.py`; commenti sul cosa invece che sul perché in `index.py` e `search.py`); docstring e commenti rimandavano ad appunti esterni al repository; la stessa costante aveva due nomi (`TOP` e `TOP_K`); due dipendenze non usate (`pandas`, `tqdm`).

**Chiesto all'AI (Cursor con Grok 4.7):** correzione con istruzioni precise, punto per punto, senza cambiare il comportamento del codice.

**Verificato con:** `git diff` letto per intero; `grep` senza risultati sui riferimenti interni; import di tutti i moduli; la stessa ricerca di prova restituisce gli stessi 5 annunci nello stesso ordine.

**Corretto nella revisione finale (Claude in chat):** la conclusione del blocco 5 sul box presentato come passeggino era sbagliata. L'annuncio `C188-de` nasce dal concetto "box pieghevole per neonato", ma il suo testo tedesco descrive un passeggino pieghevole ("Faltbarer Kinderwagen"): le risposte dei due modelli erano fedeli al testo, il difetto è nel dataset e nessun controllo automatico lo vede. Verificato leggendo l'annuncio in `data/annunci.jsonl`. Nel README: corretti anche la descrizione degli errori di lingua e la frase sulle scelte misurate; aggiunta la quantizzazione del modello locale.