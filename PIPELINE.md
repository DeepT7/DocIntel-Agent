# DocIntel Agent — Pipeline

This document records **which stages the project runs and how each stage processes
data** — the transformations, decisions, and artifacts at every step. It is a
description of the pipeline, not a usage guide (setup and commands live in
`README.md`).

- Ingestion / indexing: `app/ingestion/folder.py`, `app/ingestion/extract.py`, `app/ingestion/assets.py`, `app/ingestion/chunking.py`, `app/ingestion/raw_assets.py`
- Retrieval: `app/retrieval/retrieve.py`, `app/retrieval/embeddings.py`, `app/retrieval/embedding_cache_store.py`, `app/retrieval/store.py`
- Reasoning: `app/reasoning/rag_graph.py`, `app/reasoning/answer.py`, `app/core/prompts.py`
- Tools: `app/tools/base.py`, `app/tools/registry.py`, `app/tools/builtin/table_tools.py`, `app/tools/builtin/image_tools.py`, `app/tools/builtin/section_tools.py`, `app/tools/builtin/keyword_tools.py`
- Evaluation: `app/evaluation/run_eval.py`, `app/evaluation/answer_eval.py`

---

## 0. The stages at a glance

```mermaid
flowchart TD
    subgraph OFFLINE["OFFLINE — build the index"]
        S1["1 · Discover files<br/>+ detect changes"]
        S2["2 · Convert<br/>files -> canonical Markdown -> blocks"]
        S2B["2.1 · Smart assets<br/>extract -> filter visual junk"]
        S3["3 · Annotate blocks<br/>merge page-break tables + captions"]
        S4["4 · Chunk<br/>text chunks + table/image stubs"]
        S4B["4.1 · Raw asset store<br/>tables/*.json, images/*"]
        S6["5 · Embed & upsert<br/>dense + sparse into Qdrant"]

        S1 --> S2 --> S3 --> S4 --> S6
        S2 -. "blocks" .-> S3
        S2 -. "PDF picture boxes / Office media / local refs" .-> S2B
        S2B -. "filtered images + manifest" .-> S4
        S4 -. "chunks + table/image stubs" .-> S6
        S4 -. "raw tables + images" .-> S4B
        S6 -. "points (stubs + pointers)" .-> S4B
    end

    subgraph ONLINE["ONLINE — answer a question"]
        Q1["7 · Retrieve<br/>hybrid dense + BM25 (RRF)<br/>+ table_number filter"]
        Q2["8 · Score gate<br/>drop chunks below threshold<br/>(locked chunks always pass)"]
        Q5["9 · Answer<br/>hydrate table/image stubs -> prompt<br/>tools: read_raw_table, read_section, read_page, get_document_insight, inspect_image, web_search"]

        Q1 --> Q2 --> Q5
        Q5 -. "read_raw_table(asset_id)" .-> S4B
        Q5 -. "web_search(query)" .-> Q6["Tavily web search"]
    end

    S6 -. "docs_local collection" .-> Q1
```

Data moves through the stages as a chain of representations:

```
files ─► canonical Markdown ─► blocks ─► annotated blocks ─► chunks (text + table_stub + image_stub) ─► Qdrant points
      └─► smart assets ─► filtered images + manifest ─► data/index/assets/images/<file_id>/
                          raw tables (from chunks) ─► data/index/assets/tables/<file_id>.json
question ─► standalone query ─► ranked chunks ─► hydrate table_stubs from raw JSON ─► prompt ─► answer
```

**Core idea — raw on disk, stub/pointer in the index.** Table bodies and image
pixels are **not** embedded. A compact `table_stub` / `image_stub` is embedded for
retrieval; the full content stays on disk and is reached by a deterministic
`asset_id` (and `asset_path`) at query time.

---

## 1. Discover files & detect changes

**Component:** `sync_folder()` in `app/ingestion/folder.py`.

**Processing**

1. `snapshot(root)` (`app/indexing/scanner.py`) walks `data/docs/` recursively and
   keeps files whose suffix is in `SUPPORTED_EXTENSIONS`; any path containing a
   hidden segment (`.something`) is skipped. Only **metadata** is collected
   (`rel_path`, `name`, `size`, `mtime_ns`) — file contents are not opened.
   ```python
   SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".docx", ".pptx",
                           ".pdf", ".html", ".htm"}
   ```
2. Metadata is compared against the SQLite **file-state cache**
   (`data/index/metadata.sqlite3`, table `file_state`), which stores `size`,
   `mtime_ns`, `content_hash`, `status` and `index_version` per
   `(scope, rel_path)`. The same database file also holds the `embedding_cache`
   table (§5), so vector and metadata state stay in one WAL file.
3. Three sets are derived:
   - **changed** — new path, `size`/`mtime_ns` differs, previous status was
     `pending`/`error`, or `INDEX_VERSION` changed
   - **deleted** — cached but no longer on disk
   - **unchanged** — identical metadata, fully skipped (no hash, no read)
4. **Hash confirmation:** a file whose mtime/size changed is hashed with SHA-256.
   If the hash equals the cached one (e.g. `touch`), its metadata is refreshed and
   it is not re-chunked/re-embedded.
5. The cache is cleared (forcing a full re-index) when the collection was just
   rebuilt or `INDEX_VERSION` was bumped.

**Output:** the lists `changed` / `deleted` and the metadata snapshot. `file_state` is
the only change-detection state; the old JSON manifest is no longer written or read.

For real-time updates the **watcher** bypasses this scan entirely: it enqueues only
the changed paths into the debounced background worker (see `INDEXING.md`).

**Design point:** change detection is **path-based**. A file's identity is
`file_id = md5(relative_path)`, so a rename is seen as delete + add.

---

## 2. Convert every document to canonical Markdown

**Component:** `canonical_markdown()` + `extract_blocks()` in `app/ingestion/extract.py`.

**Processing**

Every supported file is first converted to **one canonical Markdown string**, then a
single Markdown parser turns that string into **ordered blocks**, so structure
(headings, paragraph breaks, table position) survives:

| Block | Shape |
| --- | --- |
| `heading` | `{"type": "heading", "level": int, "text": str}` |
| `text` | `{"type": "text", "text": str}` |
| `table` | `{"type": "table", "rows": [[str, ...], ...]}` |
| `picture` | `{"type": "picture", "text": str}` |

For **paginated formats** every block also carries a 1-indexed `page`
(`{"type": ..., "page": int}`): the PDF page number or the PPTX slide number. Other
formats have no page boundaries and omit `page`.

| Format | Canonical source | How it processes |
| --- | --- | --- |
| `.md` / `.markdown` | file text | Already canonical; read as-is. |
| `.html` / `.htm` | **MarkItDown** | BeautifulSoup first removes page boilerplate (`script`, `style`, `noscript`, `nav`, `footer`, `header`, `aside`), then MarkItDown converts the cleaned HTML to Markdown. |
| `.docx` / `.pptx` / `.txt` | **MarkItDown** | MarkItDown converts the document to Markdown (headings, lists, tables and slide titles are preserved). PPTX is split per slide on MarkItDown's `<!-- Slide number: N -->` markers, so each block gets its `page` = slide number. |
| `.pdf` | **pymupdf4llm** (PyMuPDF) | `pymupdf4llm.to_markdown(page_chunks=True)` renders each page separately, so blocks are built **per page** and tagged with `page` = PDF page number. Text inside picture regions is emitted as `picture` blocks. |
| anything else | — | Rejected. The scanner never enqueues unsupported formats (standalone spreadsheets, images and source code are skipped). |

**Normalisation** (`_normalize_markdown`)

- Fenced code and PyMuPDF4LLM's `<!-- Start/End of picture text -->` markers are
  protected first. HTML comments outside code are then removed; comments inside
  code samples survive. The picture markers are kept because they identify
  picture regions.
- Image references (`![alt](path)`) are removed from the body text; local image
  files are still captured separately as visual assets (§2.1). `<br>` becomes a space
  and `&nbsp;`/non-breaking spaces become normal spaces.
- Line endings, trailing whitespace and runs of 3+ blank lines are normalised.

**Markdown parsing** (`_blocks_from_markdown`)

- `#` lines become `heading` blocks (level = number of leading `#`).
- Pipe tables become `table` blocks; the `| --- |` alignment row is dropped.
- Fenced code blocks are kept as `text` (a `#` inside code is never a heading).
- Other text accumulates into paragraph blocks; picture markers become `picture`
  blocks.

**Output:** an ordered `list[dict]` of blocks per file.

---

## 2.1 Extract & filter visual assets (smart asset extraction)

**Component:** `extract_assets()` in `app/ingestion/assets.py`.

**Processing**

Every indexed file also passes through a visual-asset pass. Extraction differs by
container, but filtering is shared:

| Source | Candidate extraction |
| --- | --- |
| `.pdf` | `pymupdf4llm` layout marks picture regions (`class = "picture"`); `pymupdf` renders each region to PNG at `ASSET_PDF_DPI`. This captures vector charts and scanned pages, not just embedded raster xrefs. The nearest caption box is attached when present. |
| `.docx` | `zipfile` reads image parts referenced by `word/document.xml` (plus footnotes/endnotes). Header/footer logos and unused media are never candidates. DrawingML `wp:extent` gives the displayed size in inches. |
| `.pptx` | `zipfile` reads image parts referenced by `ppt/slides/slideN.xml`. Slide masters/layouts and template logos are excluded. DrawingML `a:ext` gives the displayed size in inches. |
| `.md` / `.markdown` / `.html` / `.htm` | `_markup_candidates()` resolves local image references (`![alt](src)` / `<img src>`) that point to a real file next to the document; remote and data-URI sources are ignored. |
| `.txt` | No embedded image assets; the pass is a no-op. |

**Filtering** — a candidate is rejected when any check fails:

- `tiny_file` — smaller than `ASSET_MIN_BYTES`.
- `too_small` / `too_small_area` — pixel dimensions or area below the minimum.
- `thin` — aspect ratio above `ASSET_MAX_ASPECT_RATIO` (rules, dividers, banners).
- `blank` — ink ratio below `ASSET_MIN_INK_RATIO` (uniform/blank blocks).
- `small_on_page` — displayed too small: PDF bbox in points, or Office DrawingML
  extent in inches. This is what removes most logos and icons.
- `repeated` — the same small image appears `ASSET_REPEAT_COUNT` or more times
  (template logo/watermark).
- `unsupported_format` — image format PyMuPDF cannot decode (e.g. EMF/WMF/SVG).

**Output:** `data/index/assets/images/<file_id>/` containing the kept images plus
`manifest.json` (asset paths, page/slide, pixel/display size, bbox, caption,
sha256, entropy and rejection counts). Each kept image is later turned into an
`image_stub` chunk (see §4). `remove_raw_assets()` deletes both this directory and
the file's table manifest when the document is deleted.

**Standalone CLI:** `python -m app.ingestion.assets --root data/docs`.

---

## 3. Annotate blocks (page-break merge + captions)

**Components:** `_merge_page_break_tables()` then `_attach_table_captions()` in
`app/ingestion/chunking.py` (`build_chunks_for_file` runs
`_attach_table_captions(_merge_page_break_tables(extract_blocks(path)))`).

**Processing**

1. **Page-break table merge** (`_merge_page_break_tables`): a table split across
   pages is a `table` followed by another `table` — possibly with a short page
   marker (`"2"`, `"Page 3"`, `"continued"`) between them. They are merged when
   the second table has **no author caption** and the **same column count** as
   the first. If the second table repeats the header row, that row is dropped.
2. **Caption resolution** (`_attach_table_captions`): for each `table` or
   `picture` block, `_adjacent_caption()` looks at the neighbouring text blocks
   (the one **below first**, then the one above) and matches authored captions
   with two regexes:
   ```
   TABLE_RE  = ^\s*\**\s*(table|bảng)\s*([A-Za-z]?\.?\d+(?:\.\d+)*[a-z]?)\s*[:.\-]
   FIGURE_RE = ^\s*\**\s*(figure|hình)\s*([A-Za-z]?\.?\d+(?:\.\d+)*[a-z]?)\s*[:.\-]
   ```
   A trailing `:` `.` or `-` is required, so a reference like "Table 3 shows" does not
   match; dotted numbers (2.1, A.1, 3.2a) are kept whole.
3. Decisions:
   - A **table** with a "Table N:" caption is annotated with `caption` + `table_number`.
   - A **picture** region is kept **only if** its caption says "Table N" (the region is
     actually a boxed table); it is promoted to a `table` block using its text as
     content (`rows=[]`, `content=<text>`). Figure/chart text regions are **dropped** —
     real figures are captured separately as image assets (§2.1) and indexed as
     `image_stub` chunks (§4).
   - The caption block is marked consumed so it is not duplicated in the body.

**Output:** a new block list where page-split tables are merged and tables carry
captions.

---

## 4. Chunk blocks (text + table/image stubs)

**Component:** `build_chunks_for_file()` in `app/ingestion/chunking.py`; raw table
storage in `app/ingestion/raw_assets.py`.

**Processing**

The chunker walks the annotated blocks and tracks the **current heading** (initially
`"Overview"`):

| Incoming block | Processing |
| --- | --- |
| `heading` | Flush the body buffered under the previous heading (`emit_body()`), then push a node on the heading stack. **Every heading level is a chunk boundary.** The node gets a **positional id** (`x1`, `x1.x2`, …; `-2` on duplicates), a clean title, a parsed section number and a depth. A heading is **never emitted as a chunk by itself** — it becomes the `section_id`/`section_ancestors` (and a clean text prefix) of the chunks that follow. |
| `text` / `picture` | Appended to a running `body` buffer as `(text, page)` units. |
| `table` | Flush the body, then emit **one atomic `table_stub` chunk** (never split, tagged with the table's `page`) and append a pointer line to the prose. See below. |

### 4.1 Table stub + raw store

For each table the chunker:

1. Computes a deterministic id `table_id = "{file_id}_{section_id}_t{index}"`.
2. Extracts `headers = rows[0]` and `row_keys` = first-column labels of the body
   rows (capped at `MAX_ROW_KEYS = 40`).
3. Emits a compact **`table_stub`** chunk whose text is:
   ```
   Caption: <author caption, else table_caption(rows)>
   Columns: <comma list of headers>
   Row Entities: <comma list of row_keys>
   ```
   The **data rows themselves are not embedded** — only this semantic summary. The
   `table_id` and row count live in the payload, not the embedded text.
4. Appends a reference line `[Ref Table: <table_id> - <caption>]` to the running
   body, so prose and table stay linked.
5. Appends the **full raw table** (`headers`, `rows`, `content`, `caption`,
   `table_number`, `section_id`, `breadcrumb`, `row_count`, `col_count`) to the
   file's table manifest, written to `data/index/assets/tables/<file_id>.json`.

A picture region promoted to a table (`rows=[]`, `content=<text>`) keeps its
extracted text in the stub (there are no columns/rows to summarize) and stores
`content` in the manifest; `read_raw_table` returns no rows for it and callers
fall back to the stub text.

### 4.2 Image stub + pointer

After the block walk, the kept images from `extract_assets()` become **`image_stub`**
chunks (no VLM call at ingest):

1. Deterministic id `image_id = "{file_id}_s0_p{index}"` (bound to the `Overview`
   section, since the asset manifest carries no section mapping).
2. Stub text (id/path live in the payload only):
   ```
   [Image: <caption>]     # or [Image: figure] when there is no caption
   ```
3. A reference line `[Ref Image: <image_id> - <caption>]` is appended to the body.

### 4.3 Text splitting & page tagging

`emit_body()` passes its buffered `(paragraph, page)` units to
`_pack_units(units, CHUNK_TARGET_CHARS=1200, CHUNK_MAX_CHARS=1800)`, which uses the
same greedy packing as `_split_text` so the chunk text is unchanged, but tags each
chunk with the **page of the paragraph it begins with** (its first unit):

- Paragraphs (split on blank lines) are greedily packed up to 1200 chars.
- Any single paragraph longer than 1800 chars is hard-split at fixed intervals; each
  fragment inherits that paragraph's `page`.
- A chunk may span a page break (a section can run across pages); it records its
  **starting** page, not the last one. `heading`/`table` still bound chunks, so a
  chunk never crosses a section or a table.
- Unpaginated formats produce units with `page=None`, so their text chunks have no
  `page` (as do image stubs built from an asset manifest entry without a page).

Every emitted piece becomes a chunk record built by `_chunk_record`:

```python
header   = f"[Document: {file_name} | Section: {breadcrumb}]"  # clean, max 3 levels
text     = f"{header}\n\n{part}".strip()                         # self-describing prefix
chunk_id = f"{file_id}:{seq}"                                   # seq is per-file and monotonic
```

Fields: `chunk_id, file_id, path, url, title, file_name, section_heading, section_level,
section_depth, breadcrumbs, breadcrumb_levels, section_id, section_ancestors,
section_titles, section_depths, section_numbers, section_title_clean, section_number,
raw_heading, chunk_type, context_header, doc_type, char_count, text`, plus `page`
(1-indexed PDF page / PPTX slide of the chunk's first passage; absent for
unpaginated formats). Stub chunks add `asset_id`, `asset_path`, `caption`,
`headers`, `row_count` (and `table_number` for tables).

**Resulting rules**

- A table is always exactly one `table_stub` chunk; a text run is ≥1 chunk depending on length.
- A heading with no body produces no chunk of its own, but its node still appears in the
  canonical tree when any descendant chunk carries it in `section_ancestors`.
- `section_id` is purely positional: `x1`, `x1.x2`, … (a `-2` suffix disambiguates
  duplicates), so every id is unique. Printed section numbers (`4.1`) are stored as
  metadata, not used to build the id.
- A table stub shares its section's `section_id`; asking for that section returns prose **and**
  table stubs.
- The contextual header uses clean titles (no `**`, no synthetic `(Table)` suffix).

**Output:** `list[dict]` of chunk records for the changed files, plus
`data/index/assets/tables/<file_id>.json` (raw tables) and the image files/manifest
written in §2.1.

---

## 5. Embed chunks (with cache)

**Components:** `sync_folder` + `app/retrieval/embedding_cache_store.py` +
`app/retrieval/embeddings.py`.

**Processing**

1. The **dense embedding cache** is a table in the same SQLite file as the file
   state, keyed by the digest of the chunk text and scoped by model:
   ```sql
   CREATE TABLE embedding_cache (
       text_hash  TEXT,   -- sha256 hex of the chunk text
       model      TEXT,
       dim        INTEGER,
       embedding  BLOB,   -- float32, dim * 4 bytes
       created_at REAL,
       PRIMARY KEY (text_hash, model)
   );
   ```
2. `get_many([c["text"] for c in chunks], model)` is one batched
   `WHERE model = ? AND text_hash IN (...)` — a B-tree lookup that returns **only the
   vectors this run needs**, never the whole cache. `pending` is whatever is missing.
3. `embed_texts()` batches the pending texts to OpenRouter
   (`OPENROUTER_EMBEDDING_MODEL`, default `qwen/qwen3-embedding-8b`) with
   retry/backoff.
4. Each freshly embedded batch is written with `INSERT OR REPLACE` before the next
   batch starts, so a crash mid-run keeps every batch already paid for.

**Key property:** the table carries **only vectors**, keyed by text digest — no chunk
metadata and no copy of the text (the hash is enough to look a row up). Chunk type and
position come from the chunk record / Qdrant payload, not from the cache. Memory stays
flat regardless of corpus size: a one-file re-index touches a few dozen rows, not the
whole store.

**Output:** a dense vector for every chunk (from cache or freshly embedded).

---

## 6. Index into Qdrant

**Components:** `_ensure_collection()`, the upsert loop in `sync_folder`.

**Processing**

1. `_ensure_collection()` guarantees the collection schema. It recreates the
   collection when `--reset` is set, or when the dense vector name/dimension / sparse
   vector changed **and the collection is empty** (brand-new). On a schema mismatch in
   a non-empty collection it raises instead of deleting silently —
   `python -m app.ingestion.folder --root <dir> --reset` is required to rebuild.
   `sync_folder` also self-heals: if the live point count is below what `file_state`
   expects (an empty/wiped store), it forces a re-index of every file.
2. Every chunk is written as a `PointStruct` with **two vectors**:
   ```python
   models.PointStruct(
       id=point_id_for(chunk["chunk_id"]),                 # uuid5(chunk_id) — stable
       vector={
           "dense": embeddings[chunk["text"]],                              # semantic
           "bm25":  models.Document(text=chunk["text"], model="Qdrant/bm25"),  # sparse, IDF
       },
       payload={ chunk_id, file_id, path, url, title, file_name,
                 section_id, section_ancestors, section_titles, section_depths,
                 section_numbers, section_title_clean, section_number,
                 raw_heading, chunk_type, section_heading, section_level,
                  section_depth, breadcrumbs, breadcrumb_levels, context_header,
                  doc_type, char_count, text, page, caption, table_number,
                  asset_id, asset_path, headers, row_count },     # stub -> raw pointer
    )
    ```
    - `page` is an integer (PDF page / PPTX slide) filterable in Qdrant; `null` for
      unpaginated formats. It is what `page_chunks()`/`read_page` filter on.
    - The **sparse BM25 vector** is encoded client-side by Qdrant's FastEmbed; the
     collection applies **IDF** when scoring.
   - `point_id = uuid5(NAMESPACE_URL, chunk_id)` is deterministic, so re-runs overwrite
     the same point instead of duplicating.
   - `table_stub` / `image_stub` payloads carry `asset_id` (deterministic id),
     `asset_path` (`tables/<file_id>.json` or `images/<file_id>/<name>.png`),
     `caption`, `headers`, `row_count` — the pointer the online path uses to
     resolve the raw content.
3. Points are upserted in batches. Before re-chunking, all points of a changed/deleted
   file were already deleted by `file_id`, so nothing goes stale.
4. **Lifecycle / cleanup:** deleting a file (or re-indexing it) also calls
   `remove_raw_assets(rel_path)`, which removes both
   `data/index/assets/tables/<file_id>.json` and
   `data/index/assets/images/<file_id>/` — no orphaned assets remain.
5. The file-state cache (`metadata.sqlite3`) is rewritten with the new hashes and
   `INDEX_VERSION`.
6. **Cache maintenance:** if the cache has grown past
   `live_points * 1.5 + 200` rows, `prune_cache()` scrolls the collection for the
   chunk texts still present, hashes them, and deletes the `embedding_cache` rows the
   index no longer references (batched `DELETE`, no file rewrite).

**Collection schema**

```python
vectors_config        = { "dense": VectorParams(size=4096, distance=COSINE) }
sparse_vectors_config = { "bm25":  SparseVectorParams(modifier=IDF) }
```

**Output:** the `docs_local` collection under `output/qdrant_db/`, plus the updated
`file_state` rows and `embedding_cache` rows in `metadata.sqlite3`.

---

## 7. Retrieve (online)

**Component:** `app/retrieval/retrieve.py`.

**Processing**

- The query is embedded with the **same model used for the corpus**
  (`embed_query`), and the BM25 query is encoded by Qdrant from the raw text.
- `dense_search()` — pure semantic search over the `dense` vector.
- `vector_search()` — native **hybrid**: a dense prefetch and a sparse BM25 prefetch
  (`fetch_limit = max(3·top_k, top_k+10)`, then
  `prefetch_limit = max(fetch_limit * 2, 20)`), fused by Qdrant with **Reciprocal
  Rank Fusion**. Because RRF returns a rank aggregate (not a calibrated similarity), a
  separate dense query is run to keep a real `semantic_score` for the grading gate.
- Each hit is normalised into a result dict: `score` (fused), `semantic_score`,
  `keyword_score`, `chunk_id`, `file_id`, `url`, `title`, `section_id`,
  `section_ancestors`, `section_titles`, `section_title_clean`, `chunk_type`,
  `section_heading`, `text`, `caption`, `table_number`, plus the stub pointers
  `asset_id`, `asset_path`, `headers`, `row_count`, plus the full chunk payload
  (`path`, `root`, `file_name`, `breadcrumbs`, section depth/number fields,
  `doc_type`). `keyword_score` is always `0.0` in `vector_search` (the RRF score is
  fused, not split).
- `section_chunks(scope, path, section_ids, include_descendants=...)` is the structural
  reader: it filters `section_id` (exact leaf, used by small-to-big) or
  `section_ancestors` (parent → whole subtree) with `MatchAny(any=[…])`. Raw heading
  text is never used as a filter.
- `table_chunks(scope, table_numbers, paths=...)` is a **payload filter**, not a text
  search: it returns `table_stub` chunks whose `table_number` matches an explicit
  reference (case variants included, so "table a.1" matches "A.1"). This guarantees
  "Table N" reaches the answer even when its stub ranks poorly for the wording.

**Output:** a ranked list of chunks.

---

## 8. Reason over the query (LangGraph)

**Component:** `app/reasoning/rag_graph.py`; state in `app/core/models.py` (`RAGState`).

This is a slim agentic-RAG state machine (no LLM grading, no rewrite loop, no
separate external-search node):

```mermaid
flowchart LR
    START --> classify
    classify -- chat --> chat --> END
    classify -- followup --> condense --> retrieve
    classify -- question --> retrieve
    retrieve -- "score gate" --> answer --> END
    answer -. "web_search tool" .-> T[Tavily]
```

| Stage | Processing |
| --- | --- |
| `classify` | Route the turn to `chat`, `followup` or `question`. |
| `condense` | If there is `chat_history`, rewrite the follow-up into a standalone query; otherwise pass it through unchanged (no LLM call). |
| `retrieve` | `vector_search` (hybrid RRF) at `DEFAULT_TOP_K = 5`. Explicit "Table N"/"Bảng N" references are detected first and their stubs locked in via `table_chunks` (payload filter). At the end, a deterministic gate drops vector chunks whose `semantic_score` is below `SCORE_THRESHOLD` (0.2); metadata-locked "Table N" chunks always pass. |
| `answer` | Section-expand, **hydrate table/image stubs**, run the bounded tool loop (`read_raw_table`, `list_sections`, `read_section`, `read_page`, `get_document_insight`, `list_images`, `inspect_image`, plus `web_search` when `allow_external`), then generate. |

**Table/image hydration (answer building)** — `_sources_for_answer()` in
`rag_graph.py` runs, in order:

1. `_expand_to_sections()` — small-to-big: pull the full section a chunk belongs to.
2. `hydrate_table_stubs()` (`app/tools/builtin/table_tools.py`) — for each `table_stub`, call
   `read_raw_table(asset_id)`, render the raw rows as Markdown, and **append** it to
   the chunk text. Empty-row (picture-derived) tables and missing files fall back to
   the stub text. Large tables are truncated to `TABLE_MAX_ROWS` (40) / `TABLE_MAX_CHARS`
   (6000) with a pointer to the id.
3. `hydrate_image_stubs()` (`app/tools/builtin/image_tools.py`) — annotate each `image_stub` with its
   stored file path and metadata (size, page, caption); pixels are not inlined. Only
   images retrieval returned reach the context (their stubs already carry a real
   `asset_id`). Figures not retrieved are **not** listed up front; the model calls
   `list_images` to discover them on demand, so a text-only turn pays no image cost.
There is **no separate table pre-pass**. Unretrieved or inline-truncated tables are
reached by the answer model calling the `read_raw_table` tool (`asset_id`,
`row_keyword`, `limit`) inside the bounded tool loop.

`read_raw_table` is registered as an agent tool (`asset_id`, `row_keyword`, `limit`). Images have two tools: `list_images` (optional `offset`/`limit`;
lists each figure's id + clipped caption from the Document Cards of the documents in
scope, metadata only, paged so every figure is reachable) lets the model discover
figures the context did not show,
and `inspect_image` (`asset_id`, optional `question`) reads one: it loads the stored PNG
by validated id, sends it to a light vision model (`settings.images.vision_models`,
default `google/gemini-2.5-flash` then `qwen/qwen2.5-vl-72b-instruct` via OpenRouter)
and returns its reading as text, so the answer model can stay text-only. The simple
`answer_question()` path in `answering.py` also runs both hydration steps, so non-graph
callers see raw rows too.

**Literal lookup (`search_text`).** Vector retrieval and Qdrant's sparse BM25 both
tokenise, so exact markers (`[29]`, `ALG-3`, `QĐ-123/2025`) are diluted (`[29]` → `29`,
matching `29%`/`page 29`/`2029`). `search_text(query, doc?, limit?)`
(`app/tools/builtin/keyword_tools.py`) deliberately avoids `MatchText`: it scrolls the
scope's payloads with `with_vectors=False` and a projected `with_payload`, applies a
case-insensitive Python substring match (stop words are kept: they are ordinary text;
no regex, no word-boundary anchoring — the model decides what to search), dedupes by
`chunk_id`,
stops at `KEYWORD_SEARCH_LIMIT` (8) and reports `truncated: true` when hits remain.
It needs no re-index and no embedding call. The model chooses any word or phrase to
search (identifiers, names, numbers, symbols, codes) — there is no fixed query; the
vector/BM25 path stays the default for natural-language questions.

Sections are read on demand, not locked up front. `list_sections` (`doc` optional;
indented outline with ids/numbers/titles from the Document Card) lets the model find
an id, and `read_section` (`section` = id, number in any language, or title; `doc`
optional) reads that section including its subsections and table chunks. Matching is
pure Python (`app/tools/builtin/section_match.match_section`): exact id → exact number
(only when the number exists in this outline) → exact title; anything ambiguous or
unknown returns an error with candidates instead of guessing.
Above `SECTION_READ_MAX_CHARS` (12000) the tool returns the section intro plus its
child sections with sizes (`mode: outline`) so the model narrows down. A leaf section
that is still too long returns one bounded window (`mode: truncated`) plus
`next_offset`; calling `read_section` again with that `offset` reads the next window,
so a long leaf is fully readable instead of ending in a dead cut. Section-map entries
carry `breadcrumb` (ancestor titles) and `has_number`: unnumbered headings are marked
so the model refers to them by id, and same-numbered sections are told apart by their
breadcrumb. `build_section_tree` also carries a parent's number down to an unnumbered
child (`2.1` under `2`), so a subsection that prints no number still has a stable
reference. Each source line in the answer context shows a `Section id` and, when the chunk
carries one, a `Section number`, so a fragment that already identifies the right
section can be read directly in one tool round. When small-to-big expansion had to
stop before the whole section (per-section cap or the shared chunk budget), the last
chunk of that section ends with a `[Section ... partially shown: N of M chunks]`
note, which is the model's only deterministic signal that the text is incomplete.
This replaced the old hidden utility-LLM section resolver that ran inside
`retrieve_node`.

**Pages/slides (`read_page`).** `read_page(doc_id, pages: list[int])`
(`app/tools/builtin/page_tools.py`) reads every chunk of one document whose payload
`page` is in `pages` (1-indexed), in document order, by scrolling Qdrant with a
`page` `MatchAny` filter (`retrieve.page_chunks`). Pages may be non-consecutive. It
works only for paginated formats (PDF page, PPTX slide); for DOCX/MD/HTML/TXT it
returns a deterministic redirect (`reason: unpaginated_format`) pointing the model to
`list_sections`/`read_section`, because those formats have no fixed pages. `doc_id`
is resolved like the section tools (path, file name, or stem). Reading needs the
chunks to have been indexed with the page-tagged chunker (`INDEX_VERSION` bumped).

Supporting processing:

- Prompts are centralised in the `app/core/prompts/` package and filled with
  `__PLACEHOLDER__` tokens by a single regex pass (`_fill`), never `str.format`, to
  avoid clashing with literal JSON braces.
- Auxiliary calls (`condense`, `classify`) run on the fast, non-reasoning
  `OPENROUTER_UTILITY_MODELS`; answers run on `OPENROUTER_GENERATION_MODELS`.
- `_ready_models()` / cooldown in `app/reasoning/generation.py` skip models that recently failed.
- `clean_text()` sanitises query text (drops lone surrogates from non-UTF-8 mounts).
- Multi-turn context is kept by the CLI: history is appended after each successful
  answer, `:reset` clears it, and a declining answer is not added to history.

**Output:** the answer plus the source list of retrieved chunks.

---

## 9. Evaluate

Two independent evaluation stages measure different layers.

### 9.1 Retrieval-level — `app/evaluation/run_eval.py`

**Processing**

- Runs each retriever (`dense` = `dense_search`, `hybrid` = `vector_search`) over the
  gold question set.
- Gold labels are defined by **(url, section_heading)** and **re-pointed** to the
  current corpus on every run, so chunker changes do not silently invalidate the data.
- Retrieves at `max(k)` once, then truncates the ranked list to compute metrics at each
  `k`: `hit@k`, `recall@k`, `precision@k`, `MRR@k`, plus mean latency.
- Retrieved id lists are cached so re-scoring does not re-query.

### 9.2 Answer-level — `app/evaluation/answer_eval.py`

**Processing**

- Generates one answer per gold question via `run_rag()`, checkpointing answers after
  each question.
- An **LLM-as-judge** (`JUDGE_MODEL = OPENROUTER_UTILITY_MODELS[0]`, currently
  `qwen/qwen3-30b-a3b-instruct-2507`) scores each answer 1–5 on **faithfulness**,
  **answer_relevance**, and **citation_accuracy**.
- The judge response is parsed tolerantly (flat or nested JSON, code fences); a
  malformed response skips that question rather than crashing.

---

## 10. What each stage reads and writes

| Stage | Reads | Writes / produces |
| --- | --- | --- |
| 1 Discover | `data/docs/**`, `data/index/metadata.sqlite3` | `changed` / `deleted` sets |
| 2 Extract | file bytes | canonical Markdown -> ordered blocks (per-page tagged for PDF, per-slide for PPTX) |
| 2.1 Assets | file bytes (PDF picture boxes, Office media, local image refs) | filtered images + `data/index/assets/images/<file_id>/manifest.json` |
| 3 Annotate | blocks | merged tables + annotated blocks (captions, picture promotion) |
| 4 Chunk | annotated blocks, image manifest | chunk records; raw tables -> `data/index/assets/tables/<file_id>.json` |
| 5 Embed & upsert | chunk text (stub text included), `embedding_cache` table | dense + sparse vectors in `output/qdrant_db/` (`docs_local`), new cache rows, `file_state` rows; deletes stale raw assets |
| Cache prune | Qdrant chunk texts, `embedding_cache` hashes | `embedding_cache` rows deleted |
| 7 Retrieve | query, `docs_local`, Document Cards | ranked chunks |
| 8 Reason | ranked chunks, raw tables/images, chat history, web | answer + sources |
| 9 Eval | questions, retrievers, `run_rag` | `output/eval_report.json`, `output/answer_eval/*.json` |

---

## 11. Invariants the pipeline relies on

- **Identity is path-based.** `file_id = md5(relative_path)`, so renaming a file means
  deleting the old points and adding new ones.
- **Chunk text contains `title` + `heading`.** Renaming a file or changing a heading
  changes the chunk text, which invalidates the cache entries for that file.
- **Raw on disk, stub/pointer in the index.** Table rows and image pixels are never
  embedded. A `table_stub`/`image_stub` carries only a semantic summary plus an
  `asset_id`/`asset_path` pointer; the full data lives in `data/index/assets/` and is
  fetched by id at query time.
- **Table/image ids are deterministic.** `table_id = "<file_id>_<section_id>_t<i>"`,
  `image_id = "<file_id>_s0_p<i>"`; re-indexing the same file yields the same ids, so
  pointers and manifests stay consistent.
- **A table is one atomic `table_stub`.** Tables are never split; page-split tables are
  merged at ingestion, and the authored "Table N" caption is the primary retrieval
  signal (the stub embeds columns + row entities, not the data rows).
- **Pictures are only promoted when captioned "Table N".** Figure/chart picture text is
  dropped from the body; real figures are indexed separately as image stubs.
- **Only informative images are stored as assets.** Tiny, thin, blank, repeated or
  unsupported images never reach `data/index/assets/`; asset extraction failure
  must never block text indexing.
- **The embedding cache is not a chunk store.** It holds `(text_hash, model) -> vector`
  and nothing else — no text, no metadata; chunk type is read from the Qdrant payload
  (`table_stub`/`image_stub`, plus `asset_id`, `caption`, `table_number`).
- **Retrieval uses payload metadata, not text matching, for references.** "Table N" uses
  a `table_number` filter (`table_chunks`); hydration uses `asset_id`, never a path
  guess.
- **Sections are identified by positional paths, not heading text.** `section_id`
  (`x1`, `x1.x2`; `-2` on duplicates) and
  `section_ancestors` are generated at ingestion; `MatchAny` on `section_ancestors`
  returns a parent's whole subtree. `section_heading` is display / evaluation metadata
  only and must never be used as a retrieval filter.
- **The Document Card is the outline source of truth.** `outline_tree`, `tables` and
  `images` are refreshed by `POST /api/sync`; chat reads them from the RAM-cached
  registry and does not scroll Qdrant to build an outline or table manifest.
- **`INDEX_VERSION` is the re-index switch.** Bump it whenever extraction/chunking
  changes, to force a full re-index without a manual reset. (Currently `"15"`;
  `outline_version` `3`.)
