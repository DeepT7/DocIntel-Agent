# DocIntel Agent

A local-document intelligence RAG agent for PDF, Office, HTML, Markdown and text files.

It converts every supported document to canonical Markdown, turns it into structured
sections and context-rich chunks, embeds them into a local Qdrant index, and answers
questions through a LangGraph state machine that combines dense + keyword retrieval
with an optional web-search tool the answer model can call on demand.

```
data/docs (PDF/DOCX/PPTX/HTML/MD/TXT)  →  canonical Markdown  →  blocks  →  chunks  →  embed  →  Qdrant
                                                                                              │
       question + chat history  →  classify ─┬─ chat ─────────────► reply
                                             └─ (condense) → retrieve → answer
                                                              │          │
                                                      score gate   web_search tool
                                                    (drop weak)     (allow_external)
```

> **[PIPELINE.md](PIPELINE.md)** records the pipeline stages and how each one
> processes data (transformations, decisions, inputs/outputs).
>
> **[INDEXING.md](INDEXING.md)** documents the incremental indexing subsystem:
> metadata-only scanning, the SQLite file-state cache, the debounced background
> worker, real-time folder watching and on-demand content reads.

---

## Features

- **Canonical-Markdown ingestion** — MarkItDown converts `.docx`, `.pptx`, `.html`
  and text, pymupdf4llm converts `.pdf` page by page, and `.md` is already
  canonical; one shared Markdown parser then preserves headings, lists, code fences
  and tables. PDF blocks carry their PDF page, PPTX blocks their slide number.
- **Smart asset extraction** — PDF picture regions are rendered with PyMuPDF and
  Office media is read from the ZIP container; tiny icons, logos, rules, blank
  blocks and repeated template images are filtered out before storage.
- **Structure-aware chunking** — every chunk carries title + breadcrumbs + section
  heading so retrieved text is self-describing; tables stay atomic with captions.
  Every heading level bounds a chunk, and each chunk records the page/slide of its
  first passage (integer `page`, filterable in Qdrant).
- **Incremental indexing** — metadata-only scan, content-hash confirmation, an
  embedding cache in SQLite keyed by chunk-text hash, debounced watcher; only changed
  files are re-chunked.
- **Document cards & outlines** — one cached card per file (title, summary, keywords,
  canonical section tree) so chat can resolve document/section references.
- **Hybrid retrieval** — dense vector search fused with a sparse BM25 vector
  (native Qdrant RRF), then a cosine score gate.
- **Web-search tool** — the answer model can call a Tavily-backed `web_search`
  tool when the documents do not cover the question (off unless `allow_external`).
- **Deterministic score gate** — retrieval keeps only chunks above a cosine
  threshold, with no extra LLM grading call.
- **Multi-turn conversation** — the CLI keeps chat history and a `condense` node
  rewrites each `followup`-intent turn into a standalone question before retrieval
  (plain `question` turns never enter `condense`), so pronouns and elided
  references resolve against earlier turns.
- **Evaluation harness** — `hit@k`, `recall@k`, `precision@k`, `MRR@k` over a
  49-question gold set, with caching and per-category / per-difficulty breakdowns.
- **Answer-level evaluation** — an LLM-as-judge scores faithfulness, answer relevance,
  and citation accuracy of the generated answers. The judge is `OPENROUTER_UTILITY_MODELS[0]`.
- **Optional Langfuse tracing** — opt-in, no-op when keys are absent.
- **OpenRouter-backed** — embeddings (`OPENROUTER_EMBEDDING_MODEL`) and answer
  generation (multi-model fallback chain with `require_parameters`, so only
  tool-capable endpoints are routed to).

---

## Repository layout

```
.
├── app/
│   ├── core/
│   │   ├── config/            # typed settings (pydantic-settings), one file per group
│   │   ├── models.py          # TypedDicts for chunks, answer results, RAG state
│   │   ├── prompts/           # prompt templates (incl. tool prompts)
│   │   ├── sections.py        # section-tree helpers
│   │   └── tracing.py         # optional Langfuse helpers (no-op when disabled)
│   ├── ingestion/
│   │   ├── extract.py         # any supported file -> canonical Markdown -> blocks
│   │   ├── assets.py          # smart visual-asset extraction + filtering
│   │   ├── chunking.py        # blocks -> section-aware chunks
│   │   ├── identity.py        # stable file/chunk ids + content hashes
│   │   ├── raw_assets.py      # raw table/image store (stubs + pointer payloads)
│   │   ├── qdrant_index.py    # collection schema, embed+upsert, cache prune
│   │   ├── sync.py            # metadata-first incremental folder sync
│   │   └── folder.py          # CLI / public ingestion entry point
│   ├── indexing/
│   │   ├── scanner.py         # metadata-only folder scan
│   │   ├── metadata.py        # SQLite file-state cache (file hash/size/mtime)
│   │   ├── watcher.py         # real-time folder watcher (polling fallback)
│   │   ├── worker.py          # debounced background index queue
│   │   ├── pipeline.py        # watcher batch -> index writer
│   │   ├── manager.py         # per-scope watcher/indexer lifecycle
│   │   ├── maintenance.py     # per-scope prune (TTL, cleanup)
│   │   └── content.py         # on-demand raw file reads
│   ├── retrieval/
│   │   ├── embeddings.py      # OpenRouter embedding client (batch + retry)
│   │   ├── embedding_cache_store.py # SQLite embedding cache (text hash -> vector)
│   │   ├── store.py           # Qdrant client + single-process lock (`--stop`)
│   │   └── retrieve.py        # dense_search + vector_search (RRF hybrid)
│   ├── reasoning/
│   │   ├── answer.py          # prompt building, generation, follow-up condensing
│   │   └── rag_graph.py       # LangGraph pipeline + interactive Rich CLI
│   ├── capabilities/          # HTTP capabilities: ask/outline/sync/registry
│   ├── evaluation/
│   │   ├── run_eval.py        # retrieval benchmark over the gold question set
│   │   └── answer_eval.py     # answer-level evaluation with an LLM-as-judge
│   └── server/                # FastAPI API + static browser UI
├── data/
│   ├── docs/                  # source documents (PDF/DOCX/PPTX/HTML/MD/TXT)
│   ├── eval/questions.json    # hand-curated gold questions
│   └── index/                 # metadata.sqlite3 (file state + embedding cache), registry/insights, assets/
├── output/                    # local Qdrant storage + evaluation reports
├── tests/
├── requirements.txt
└── .gitignore
```

---

## Requirements

- Python 3.13+
- A local Qdrant store (no server needed — the `qdrant-client` embedded path mode is used)
- API keys depending on the providers you enable (see below)

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Configuration

Create a `.env` in the project root. Only the keys for the providers you use are required.

| Variable | Purpose | Default |
| --- | --- | --- |
| `TAVILY_API_KEY` | Tavily web search backing the `web_search` tool | — |
| `OPENROUTER_API_KEY` | OpenRouter embeddings + generation | — |
| `OPENROUTER_EMBEDDING_MODEL` | Embedding model on OpenRouter | `qwen/qwen3-embedding-8b` |
| `OPENROUTER_GENERATION_MODELS` | Comma-separated fallback chain, tried in order | `z-ai/glm-4.7-flash`, `deepseek/deepseek-v4.1-flash`, `qwen/qwen3-30b-a3b-instruct-2507` |
| `LANGFUSE_PUBLIC_KEY` | Enables tracing when set (with secret key) | — |
| `LANGFUSE_SECRET_KEY` | Enables tracing when set (with public key) | — |
| `LANGFUSE_BASE_URL` | Langfuse host (self-hosted / cloud region) | SDK default |
| `LANGFUSE_TRACING_ENABLED` | Set to `false` to force tracing off | `true` |

> **Important:** corpus embeddings and query embeddings must use the *same* model.
> The embedding cache is scoped by model string, so changing
> `OPENROUTER_EMBEDDING_MODEL` triggers a re-embed rather than mixing vector spaces.

### Pipeline constants

Configuration is a typed, nested settings tree in **`app/core/config/`**
(`pydantic-settings`), split one file per subsystem. New code reads it directly:

    from app.core.config import settings
    settings.retrieval.default_top_k

Every value can be overridden without touching code via the **`DOCINTEL_`**
environment or `.env`, nesting groups with a double underscore:

    DOCINTEL_RETRIEVAL__DEFAULT_TOP_K=10 uvicorn app.server.main:app --port 8756
    DOCINTEL_EMBEDDINGS__RETRYABLE_STATUS_CODES=429,500,503

Start the server from the repository root (module form uses dots, never slashes):

    uvicorn app.server.main:app --port 8756    # hoặc: python -m app.server.main

Key groups (see each file for the full list and defaults):

- `paths.py`: `data_dir`, `docs_dir`, `index_dir`, `state_path`
- `ingestion.py`: `chunk_target_chars` (1200), `chunk_max_chars` (1800),
  `index_version`, `upsert_batch_size`, `breadcrumb_max_depth`, plus asset
  filters (`asset_min_width`, `asset_max_aspect_ratio`, `asset_min_ink_ratio`,
  `asset_pdf_dpi`, `asset_office_min_display`, `asset_repeat_count`, ...)
- `embeddings.py`: `provider`, `model_name`, `openrouter_model`, `dim`, plus
  retry (`max_retries`, `base_delay`, `request_timeout`, ...)
- `store.py`: `qdrant_url`, `qdrant_path`, `collection` (`docs_local`),
  `hybrid_prefetch_limit`, `scroll_page_size`, ...
- `retrieval.py`: `default_top_k` (5), `ask_top_k` (8), `reference_penalty`, ...
- `generation.py`: model chains, retry/cooldown, token budgets (`MAX_TOKENS`),
  history windows
- `websearch.py`: `tavily_api_key`, `search_depth` (`basic`), `max_results` (5),
  `result_max_chars`, `timeout`
- `graph.py`: reasoning-graph caps and gates (`max_section_chunks`,
  `score_threshold`, `tool_loop_max_rounds`, ...)
- `capabilities.py`, `state.py`: card budgets, file-list cap, session limits

The old flat imports (`from app.core.config import DEFAULT_TOP_K`) still work
through a compatibility facade in `config/__init__.py`; prefer `settings.*`.

Naming convention: `DOCINTEL_<GROUP>__<FIELD>`.

---

## Usage

Run every stage from the repository root so the `app` package imports resolve.

> **One process at a time (embedded Qdrant).** The vector store is embedded
> (`output/qdrant_db`) and keeps a file lock, so only **one** process may use it.
> Do not run the API server and a CLI/eval at the same time, and never start the
> server with `--reload`. Check who holds the lock with
> `python -m app.retrieval.store`, release it with
> `python -m app.retrieval.store --stop`, then retry. For genuine concurrent
> access, run a Qdrant server and set `QDRANT_URL` (embedded mode is bypassed).
>
> The single-process lock is enforced by `app/retrieval/store.py`; the error
> message names the holding pid.

### 1. Ingest and index

```bash
python -m app.ingestion.folder --root data/docs
```

Every supported file is converted to canonical Markdown first (MarkItDown for
`.docx` / `.pptx` / `.html` / `.txt`, pymupdf4llm for `.pdf`, read as-is for
`.md`), then parsed into ordered blocks and chunked. The sync is incremental:
metadata diffs and content hashes limit re-chunking/re-embedding to files that
really changed. Embeddings are cached in SQLite by chunk-text hash
(`embedding_cache` table in `data/index/metadata.sqlite3`), so a re-index only reads
back the vectors it needs instead of loading the whole cache into memory.

Use `--reset` to rebuild the collection from scratch. Cached embeddings that the
index no longer references are pruned automatically at the end of a sync, once the
cache has grown past `live_points * 1.5 + 200` rows.

Visual assets are extracted automatically for each changed PDF/DOCX/PPTX and
stored under `data/index/assets/<file_id>/`. To run only that stage:

```bash
python -m app.ingestion.assets --root data/docs
```

### 2. Ask questions

```bash
python -m app.reasoning.rag_graph        # interactive Rich CLI
```

The CLI renders the answer as Markdown and prints a source table with title,
section, and URL. It keeps **conversation history**, so follow-up questions work:
each `followup`-intent turn is condensed into a standalone query before retrieval,
and when that rewrite changes the query the CLI prints it as `↳ Standalone query:`.

| Command | Effect |
| --- | --- |
| `exit` / `quit` / `:q` | Leave the CLI |
| `:reset` / `reset` / `clear` | Clear conversation history and start a new topic |
| `:web` | Toggle web search (Tavily) on/off |
| `:think` | Toggle thinking mode (model reasoning) on/off |

### Answer options (web + CLI + API)

Two per-question options are exposed on every surface; both default to **off**:

| Option | API field | Effect |
| --- | --- | --- |
| **Web search** | `allow_external` | Lets the answer model call the Tavily `web_search` tool when the documents are not enough. Off keeps answers strictly local. |
| **Think** | `thinking` | Let the answer model reason before answering. Slower and more expensive, but better on multi-step/comparison questions. Router/condense helpers stay non-thinking. |

In the web UI, two mode chips (**Web search**, **Think**) sit in the composer bar
left of the send arrow. Each lights up when active, and the choice is remembered
in `localStorage` and sent with each request:

```bash
curl -X POST http://127.0.0.1:8756/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"compare the two papers","allow_external":true,"thinking":true}'
```

Thinking mode uses the larger `answer_thinking` / `no_context_thinking` token
budgets (see `app/core/config/generation.py`), because hidden reasoning tokens
count against the completion.

### 3. Benchmark retrieval

```bash
python -m app.evaluation.run_eval --retriever all --k 1 3 5 10
```

Useful flags:

| Flag | Effect |
| --- | --- |
| `--retriever {vector,hybrid,all}` | Which retriever(s) to score |
| `--k 1 3 5 10` | Cutoffs to evaluate |
| `--limit N` | Run only the first N questions (writes a `_limitN` report) |
| `--no-cache` | Ignore `output/eval_cache.json` and re-retrieve |
| `--delay SECONDS` | Sleep between uncached questions to avoid rate limits |
| `--no-resolve-gold` | Use the hard-coded `chunk_ids` instead of resolving by section |

Gold labels are defined by *(url, section_heading)* and re-pointed at the current
corpus on every run, so chunker changes do not silently invalidate the benchmark.

### 4. Evaluate answer quality

```bash
python -m app.evaluation.answer_eval              # generate answers + judge (cached)
python -m app.evaluation.answer_eval --judge-only # score only, reuse cached answers
python -m app.evaluation.answer_eval --no-cache   # regenerate answers and judgements
```

Answers and judgements are cached under `output/answer_eval/`, so re-runs only fill in
missing entries. The aggregated report is written to `output/answer_eval/report.json`.

---

## The RAG graph

`app/reasoning/rag_graph.py` compiles this LangGraph state machine:

| Node | Role |
| --- | --- |
| `classify` | Routes to `chat`, `followup` or `question` |
| `condense` | Rewrites a follow-up into a standalone query using `chat_history` (no-op without history) |
| `retrieve` | `vector_search` over Qdrant (dense + sparse BM25 fused by RRF), top-k, then drops chunks below `SCORE_THRESHOLD`; explicit `Table N` hits are always kept |
| `answer` | Generates the answer, with a bounded tool loop over `read_section`/`list_sections`, `read_page`, `read_raw_table`, `list_images`/`inspect_image`, `get_document_insight`, plus `web_search` when `allow_external` |

Routing: `classify → chat | (condense) → retrieve → answer`.

Every node is wrapped in an optional Langfuse span; when tracing is off the helpers
are no-ops.

---

## Retrieval

- `dense_search(query, top_k)` — pure semantic search via Qdrant `query_points`.
- `vector_search(query, top_k)` — native hybrid: dense + sparse BM25 prefetch fused
  with Qdrant RRF inside one query. The dense cosine is fetched separately to keep a
  calibrated `semantic_score` for the relevance gate. The `retrieve` node calls this.

Last measured benchmark (`python -m app.evaluation.run_eval`, 49 questions; the
report is regenerated into `output/eval_report.json`, not committed):

| Retriever | hit@1 | recall@1 | hit@5 | recall@5 | hit@10 | MRR@10 | latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vector | 0.816 | 0.611 | 0.980 | 0.947 | 1.000 | 0.881 | ~1105 ms |
| hybrid | 0.755 | 0.587 | 0.939 | 0.865 | 1.000 | 0.848 | ~1094 ms |

On this corpus, pure dense retrieval outperforms the current hybrid fusion;
the hybrid path is kept as an evaluated alternative.

### Answer-level evaluation (LLM-as-judge)

Retrieval metrics only tell us whether the right chunk was surfaced. To measure the
**final answer**, `app/evaluation/answer_eval.py` generates one answer per gold question
and scores it with an LLM judge on three axes:

| Criterion | Mean (n=49) |
| --- | --- |
| faithfulness | 4.94 |
| answer_relevance | 5.00 |
| citation_accuracy | 4.82 |

- The judge model (`qwen/qwen3-30b-a3b-instruct-2507`) is deliberately different from
  the generation chain to avoid **self-preference bias**.
- The judge is asked for a **flat JSON object**; the parser also tolerates nested or
  loose variants, and a malformed response skips that question instead of crashing.
- Answers and judgements are cached under `output/answer_eval/`, so re-runs only fill
  missing entries; the report is written to `output/answer_eval/report.json`.

---

## Notes

- Ingestion is scoped to one local folder. Standalone spreadsheets `.xlsx` /
  `.csv` / `.tsv`, images and source-code files are skipped by the scanner.
- Web search is a single path: the Tavily-backed `web_search` tool
  (`TAVILY_API_KEY`) that the answer model may call when `allow_external` is on.
- Files in `data/` and `output/` are derived artifacts and safe to regenerate by
  re-running the pipeline stages in order.

---

## Design decisions & what we rejected

- **Custom pipeline over a framework.** Explicit retrieval/orchestration code was
  preferred over LlamaIndex/LangChain RAG abstractions, to keep full control and
  a clear understanding of every stage.
- **Cross-encoder reranking: tried and rejected.** We added a fastembed cross-encoder
  reranker (`ms-marco-MiniLM-L-6-v2` and `bge-reranker-base`) over a 20-candidate set.
  Both **lowered** MRR and hit@1/@5 versus plain dense retrieval, at every granularity
  (exact chunk, section, and document). Root cause: the bi-encoder already ranks
  strongly because chunks carry title/breadcrumb/heading prefixes, and the
  cross-encoder reordered near-miss sibling chunks above the gold section. The
  reranker was removed and the negative result kept as evidence. *Measure, don't assume.*
- **Hybrid fusion is kept but `dense_search` still wins on this corpus.** The
  benchmark below compares the RRF hybrid against pure dense retrieval; hybrid is
  kept as an evaluated alternative, not the default.
- **Model-swappable embeddings.** Corpus and query embeddings share the same model;
  the embedding cache is scoped by model string, so changing the model re-embeds
  instead of mixing vector spaces. Generation uses an OpenRouter fallback chain of
  tool-capable models (`require_parameters`) for reliability.

---

## Production considerations

This repository runs as a single local process. Moving it to a company-style
deployment changes scale and managed services, not the core patterns:

| Area | Here | At scale |
| --- | --- | --- |
| Serving | interactive CLI | FastAPI + async + streaming (SSE) |
| Vector DB | embedded Qdrant (local file) | managed (Pinecone / Weaviate / pgvector) |
| Orchestration | one process | Docker + Kubernetes / ECS |
| Config & secrets | `.env` | Vault / cloud secrets manager |
| Caching | eval cache only | Redis for retrieval + embeddings |
| Observability | Langfuse | OpenTelemetry + Prometheus / Grafana |
| CI/CD | manual | pipeline with an eval quality gate |
| Scale | single instance | autoscaling + load balancer |

The patterns used here (containerisation-friendly config, 12-factor env vars, traced
nodes, incremental indexing) transfer directly; the differences are scale, managed
services, and governance.

---

## Roadmap

- [ ] **Serving layer** — FastAPI (`/ingest`, streaming `/query`), Pydantic schemas, Docker + compose
- [x] **Answer-level evaluation** — faithfulness, groundedness, citation accuracy; LLM-as-judge
- [x] **Agentic retrieval** — slim `classify → (condense) → retrieve → answer` graph with a deterministic score gate and a `web_search` tool
- [ ] **CI quality gate** — pytest + eval thresholds to block regressions
- [ ] **Production hardening** — Redis cache, rate limiting, guardrails / prompt-injection defence
- [ ] **Web-source ingestion** — crawl/import web pages on top of the local-folder pipeline
