# read_page: page/slide numbers in Qdrant + a deterministic tool

## Goal
Make every chunk carry an integer `page` (PDF page / PPTX slide, 1-indexed) in the
Qdrant payload, and add a deterministic `read_page(doc_id, page_start, page_end=None)`
tool that reads all text + table stubs + image stubs for a page range from Qdrant.
Unpaginated formats (DOCX/MD/HTML/TXT) return a redirect hint to
`list_sections`/`read_section`.

## Why multi-file
Page boundaries are discarded during extraction today:
- `extract.canonical_markdown` flattens all PDF pages into one string.
- `_normalize_markdown` strips ALL HTML comments, which also drops MarkItDown's
  `<!-- Slide number: N -->` PPTX markers.
- `_chunk_payload` has no `page` field.
So the payload cannot hold page numbers until extraction preserves them.

## Changes

### 1. `app/ingestion/extract.py`
- Add `_pdf_page_markdowns(path) -> list[(page_number, markdown)] | None`
  using `pymupdf4llm.to_markdown(page_chunks=True)` (already used in assets.py).
  Returns `None` if PyMuPDF4LLM unavailable.
- Add PPTX path: convert via MarkItDown, split on `<!-- Slide number: N -->`
  markers BEFORE `_normalize_markdown` strips comments; give each segment its slide
  number and normalize it.
- `extract_blocks(path)`:
  - PDF  -> per-page tagged blocks `{..., "page": n}`.
  - PPTX -> per-slide tagged blocks `{..., "page": N}` (slide number).
  - others -> untagged blocks (no `page` key).
- Keep `canonical_markdown` unchanged for callers that want one string.

### 2. `app/ingestion/chunking.py`
- `_chunk_record(...)` gains `start_page: int | None`; sets `record["page"]`.
- In `build_chunks_for_file`, track the current block's `page`:
  - text/heading blocks: `page = block.get("page")`.
  - table stub: `page = block.get("page")`.
  - image stub: `page = image.get("page")` (assets already carry `page` for PDF;
    add slide for PPTX in the image record surfaced here).
- A chunk that spans pages records its starting page (documented).

### 3. `app/ingestion/qdrant_index.py`
- `_chunk_payload`: add `"page": chunk.get("page")` for every chunk type.

### 4. `app/core/config/ingestion.py`
- Bump `index_version` (e.g. "17" -> "18") to force re-index.

### 5. `app/retrieval/retrieve.py`
- `_to_result`: expose `page`.
- Add `page_chunks(scope, path, page_start, page_end=None) -> list[dict]`:
  scrolls Qdrant filtered by `path` (+ scope root) and
  `page` range condition (`Range(gte=start, lte=end)`), ordered by chunk_id seq.
- Optionally add `page_unit` to the Document Card (registry `_structural_fields`)
  derived from the extension: pdf->"page", pptx->"slide", else None.

### 6. `app/tools/builtin/page_tools.py` (new)
- `ReadPageArgs(doc_id: str, page_start: int>=1, page_end: int|None=None)`.
- `@register_tool("read_page", description="Read all text, table stubs, and image
  stubs from a specific PDF page or PPTX slide (1-indexed). Not supported for
  unpaginated formats (DOCX, MD, HTML, TXT).", args_schema=ReadPageArgs,
  max_output_chars=16000)`.
- Handler:
  - Resolve `doc_id` via the same `_resolve_doc` logic (path/name/stem) against
    `ctx.extra["doc_paths"]` or the scope's cards.
  - Determine format from extension.
  - If unpaginated (not pdf/pptx): return
    `{"error": "Document '<doc_id>' (DOCX) has no fixed page numbers. Use
    list_sections and read_section to navigate it instead.", "doc": path,
    "reason": "unpaginated"}`.
  - Else normalize page range (end defaults to start; swap if reversed), call
    `page_chunks`, render chunks in reading order (text + `[Ref Table: ...]` /
    `[Ref Image: ...]` stubs preserved), bounded by max_output_chars with a
    next-page hint.
- Register it in `app/tools/builtin/__init__.py`.
- Add a Vietnamese progress line in `answer_nodes._describe_tool_call`
  ("Reading page N…").

### 7. Tests
- Extend `tests/ingestion` (if present) to assert PDF blocks carry `page` and
  chunks carry `page`; assert DOCX has none.
- Add a tool test: unpaginated file returns the redirect message.

## Notes / caveats
- A chunk spanning a page break stores its starting page; a page read returns that
  chunk (may include a little of the next page). Acceptable for reading.
- Incremental re-index of PDFs/PPTX is required for `page` to appear; existing
  non-PDF files are re-tagged too (no page). Full reset via
  `python -m app.ingestion.folder --reset` or rely on the version bump.
- `read_page` reads from Qdrant (per user preference), not by re-parsing files.
