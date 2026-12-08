# PLAN — DocIntel: trợ lý tài liệu local-first (một lõi, nhiều bề mặt)

> Trạng thái: Phase 0 → 2 xong (test headless). Hướng mới: **API-first**, bỏ Qt/GTK/Electron cho cửa sổ chính.

## 1. Mục tiêu

Hệ thống local-first trên **thư mục tài liệu của người dùng**:

- **Main (đầy đủ)**: hỏi–đáp, tóm tắt/insight, hệ thống hóa; về sau flashcard/slide.

Mọi bề mặt **chia sẻ một lõi**: cùng scope (folder), index Qdrant, lịch sử. User trỏ folder; file đổi được **sync incremental** khi cần.

## 2. Nguyên tắc

1. **API-first** — mọi capability qua HTTP; UI chỉ là client → Main là **web trong browser**, không Qt.
2. **Một process sở hữu Qdrant** — tránh "storage already accessed".
3. **Capabilities tách khỏi UI** — logic ở `app/capabilities/`, không UI nào tự đụng Qdrant.
4. **Ambient = clipboard**, không auto-capture ở MVP (không cần Accessibility).
5. **Sync theo yêu cầu**, không watcher liên tục. Save + sync trước khi hỏi là đủ.

## 3. Chắt lọc từ Open Notebook (lfnovo/open-notebook)

| Pattern của họ | Áp dụng tại đây | Trạng thái |
|---|---|---|
| **API-first**: UI là client | FastAPI `app/server/main.py`; `/` trả trang web Main | ✅ |
| **Insight**: summary per source, tái dùng | `capabilities/insights.py` (map-reduce + cache theo hash) | ✅ |
| **Async-first**: job nền + status | `app/jobs.py`; `POST` trả `job_id`, `GET` poll | ✅ |
| **Transformation-as-data** (task = prompt config) | dự kiến `capabilities/tasks.py` | ⏳ |
| **Provider abstraction** (Esperanto) | dự kiến `app/core/llm.py` | ⏳ |
| **MCP** (agent dùng hệ thống) | dự kiến, xa | ⏳ |

**Không copy**: SurrealDB/Next.js/Docker (giữ Python/Qdrant); "add source thủ công" (giữ folder sync incremental); web-only (giữ đường ambient).

## 4. Kiến trúc

```
Một process Python
 ├─ app/ (lõi)
 │   ├─ ingestion/   extract · folder(sync, chunk, root payload)
 │   ├─ retrieval/   retrieve(hybrid + scope) · embeddings · embedding_cache_store · store
 │   ├─ reasoning/   answer(_generate) · rag_graph
 │   ├─ capabilities/  sources · sync · ask · insights
 │   ├─ jobs.py      job nền + status
 │   ├─ app_state.py scope, recent, conversations[conv_id]
 │   └─ core/        config · prompts · scope · models
 ├─ app/server/main.py   FastAPI (API-first) ──► UI web (browser) = MAIN
```

- **Main** = trang web từ FastAPI (`http://localhost:8756`). Không Qt.
- Có thể thay Main bằng **frontend TypeScript (Vite)** gọi cùng HTTP API.

## 5. Mô hình khái niệm

| Khái niệm | Ở đây | Ghi chú |
|---|---|---|
| **Scope** | một folder root (`root` payload) | chuẩn hoá `normalize_root` |
| **Source** | một file trong scope | `path`, `file_id`, `title` |
| **Chunk** | đơn vị retrieval | `dense` + `bm25`, có `table_number`/`caption`, `page` (số trang PDF / slide PPTX) |
| **Insight** | tóm tắt cache của 1 file | map-reduce, invalidate theo hash |
| **Answer** | câu trả lời hỏi–đáp trên folder | qua `rag_graph` có `scope`, đa lượt |
| **Job** | tác vụ nền | `queued\|running\|done\|error`, có `result` |

## 6. Cấu trúc file (hiện có)

```
app/core/scope.py            normalize_root
app/core/sections.py         canonical section tree: section_id/ancestors + render
app/core/prompts/            answer (system/user + manifest) / condense / classify / judge / insight
app/ingestion/folder.py      sync_folder, chunk, positional section ids (INDEX_VERSION=18)
app/retrieval/retrieve.py    vector_search(scope, paths) · section_chunks(section_id/ancestors)
app/retrieval/store.py       Qdrant client dùng chung + khoá 1 process (filelock)
app/retrieval/embedding_cache_store.py  embedding cache SQLite (text hash -> float32 BLOB)
app/capabilities/sources.py  list_sources(scope)
app/capabilities/sync.py     sync(scope)
app/capabilities/ask.py      ask(scope, query, history, allow_external, doc_paths)
app/core/scope.py list_files(scope)  # nguồn của <available_documents>
app/capabilities/insights.py summarize_source / get_insight / remove_insight
app/reasoning/rag_graph.py   run_rag(query, history, scope, doc_paths, allow_external)
app/jobs.py                  submit / get / list_jobs
app/app_state.py             scope, recent, conversations[conv_id]{messages, active_docs, primary_docs, last_used_docs}
app/server/main.py           FastAPI + trang Main HTML
```

## 7. Hợp đồng HTTP API

| Method | Endpoint | Body / Query | Trả về |
|---|---|---|---|
| GET | `/` | — | trang Main (HTML) |
| GET | `/api/health` | — | `{ok}` |
| GET | `/api/state` | `?conversation_id=` | `{scope, recent, excluded_docs, conversation_id, session, active_docs, primary_docs, last_used_docs}` |
| POST | `/api/scope` | `{path, conversation_id?}` | state mới (reset chat đang mở + working set mọi chat) |
| POST | `/api/pick-folder` | — | mở hộp thoại chọn thư mục OS → `{path}` |
| GET | `/api/tree` | `?scope=` | cấu trúc thư mục + metadata file (không đọc nội dung) |
| GET | `/api/file` | `?scope=&path=&max_bytes?` | nội dung thô / preview một file |
| GET | `/api/index/status` | `?scope=` | watcher mode, queue depth, file-state counters |
| GET | `/api/index/failures` | `?scope=` | các file index lỗi + lý do |
| POST | `/api/prune` | `?scope=&orphans=` | dọn orphan / cleanup theo scope |
| GET | `/api/settings` | — | tuỳ chọn cleanup + các folder trong index |
| POST | `/api/settings` | body cấu hình | cập nhật tuỳ chọn cleanup |
| POST | `/api/sync` | `{scope?}` | `{job_id}` (poll `/api/job/{id}` → stats) |
| GET | `/api/sources` | `?scope=` | `[{path,title,file_id}]` |
| GET | `/api/selection` | — | `{excluded_docs}` — file người dùng BỎ TÍCH |
| POST | `/api/selection` | `{paths}` | đặt loại trừ; trả `{excluded_docs}` |
| GET | `/api/outline` | `?scope=&path=` | `{title, sections:[…], tree:[{id,title,level,children}]}` |
| GET | `/api/section` | `?scope=&path=&section_id=` | chunk của các mục; `section_id` cách nhau dấu phẩy; cha → cả cây con |
| GET | `/api/registry` | `?scope=` | danh sách "thẻ căn cước" (title, summary, keywords, sections) |
| GET | `/api/card` | `?scope=&path=` | thẻ của một file |
| POST | `/api/registry` | `{scope?, force?}` | dựng thẻ còn thiếu (job nền) → `{job_id}` |
| POST | `/api/ask` | `{query, scope?, conversation_id?, path?, paths?, top_k?, history?, use_session?, use_selection?, notes?, allow_external?, thinking?, save?}` | `{answer, intent, scope_mode, conversation_id, standalone_query, sources, scope, doc_paths, routed_queries}` |
| POST | `/api/ask/stream` | cùng body với `/api/ask` | SSE (`text/event-stream`): nhiều `status {message}` rồi `done` (nguyên response `/api/ask`) hoặc `error {message}` + `done` |
| GET | `/api/session` | `?conversation_id=` | lịch sử hội thoại `[{role,content}]` |
| POST | `/api/session/clear` | `{conversation_id?}` | `{session: []}` |
| POST | `/api/conversation/new` | — | `{conversation_id}` (chat mới, rỗng) |
| GET | `/api/conversations` | — | `[{conversation_id, messages, updated_at}]` |
| GET | `/api/working-set` | `?conversation_id=` | `{conversation_id, active_docs, primary_docs}` |
| POST | `/api/working-set` | `{paths, conversation_id?}` | `{conversation_id, active_docs, primary_docs}` |
| GET | `/api/job/{id}` | — | trạng thái + result |
| GET | `/api/jobs` | — | tất cả job |

## 8. Luồng chính

**B2. Hỏi đáp trên folder (RAG đa lượt)**
```
POST /api/ask {query} (history từ session)
 → run_rag(scope): (condense nếu có history) → retrieve(scope) → score gate → answer
   → allow_external=false (mặc định): không có tool web_search → trả lời từ nguồn nội bộ
   → answer + sources
 → append_turn vào session
```

**C. Tóm tắt file (Insight)**: insight không còn endpoint riêng — nó chỉ được tạo/đọc qua tool `get_document_insight` trong lượt hỏi đáp. Hàm `capabilities/insights.summarize_source` đọc chunk file (root+path) → 1 pass ngắn / map-reduce dài → cache theo `file_hash`.

## 9. Lộ trình

- [x] **Phase 0 — lõi**: `root`/`scope`, `vector_search(scope)`, capabilities (`sources`,`sync`), `app_state`.
- [x] **Phase 0.5 — API-first + Insight + jobs**: FastAPI, `jobs.py`, `capabilities/insights.py`. Test: `/`, sync incremental, sources, insight tool + cache hit.
- [x] **Phase 2 — Hỏi đáp trên folder**: `capabilities/ask.py`; `run_rag` nhận `scope` + `allow_external`; session đa lượt. Test: hỏi tiếng Việt → có nguồn `memory.md`, follow-up condense đúng, session + clear OK.
- [ ] **Phase 2b — Main hoàn thiện**: citation click mở file; streaming; hoặc frontend TS (Vite).
- [ ] **Phase 3 — Tasks (as data + job)**: `synthesize` → `flashcards` → `slides`; mỗi task là job nền.
- [ ] **Phase 4 — Insight + polish**: embed insight (`doc_type=insight`) nếu cần; đóng gói.
- [ ] **Phase 5 — Provider abstraction + MCP** (xa).

## 10. Chạy

```bash
# Main (browser, không Qt)
pip install fastapi uvicorn
uvicorn app.server.main:app --port 8756     # KHÔNG --reload với Qdrant embedded
# mở http://localhost:8756  (Q&A + insight)
```

Chỉ mở **một** tiến trình dùng Qdrant tại một thời điểm.

## 11. Ghi chú kỹ thuật

- `root` chuẩn hoá `normalize_root` (absolute, forward slash); query lọc `root` **chính xác** (scope cha không lẫn con).
- `file_id = md5(rel_path)` — đa root thì `rel_path` trùng → trùng `file_id`; phải key theo `(root, rel_path)` khi mở rộng.
- `INDEX_VERSION=18` buộc re-upsert payload (dense tái dùng cache, không re-embed).
- Qdrant embedded chỉ một process: mọi truy cập qua `app/retrieval/store.get_client()`.
- Insight cache ở `data/index/insights/<root_key>_<file_key>.json`, invalidate theo `file_hash`; ngắn 1 pass, dài map-reduce (ngân sách theo `prompt_char_budget(MAX_TOKENS["insight_single"|"insight_map"])`).
- Embedding cache nằm trong SQLite (`embedding_cache` trong `data/index/metadata.sqlite3`), key `(sha256(chunk text), model)`, vector `float32` BLOB. Tra theo lô `IN (...)` nên chỉ đọc vector của lượt index hiện tại — RAM không tăng theo kích thước corpus. Prune = `DELETE` theo lô, ngưỡng `live_points * 1.5 + 200`. Cache JSONL cũ (`embeddings_cache.jsonl`) đã được migrate một lần sang SQLite rồi xoá (script migrate đã gỡ).
- Jobs = thread + dict trong process (đủ MVP); thay queue thật khi cần.

**Intent routing (chat / followup / question)**: mỗi lượt qua `classify_node` — utility model phân loại (đa ngữ, không liệt kê từ khoá). `chat` → `chat_node` (không retrieval); `followup` → condense → retrieval trong hội thoại; `question` → retrieval **toàn folder** (bỏ condense). Fail-safe → `question`. Pattern LlamaIndex RouterQueryEngine / semantic router.

**File manifest trong mỗi lượt answer**: `answer_node` đọc `list_files(scope)` và chèn danh sách tên file vào **user message**, ngay dưới `<context>` và trên câu hỏi (`<available_documents>`). Nhờ đó "có bao nhiêu file" / "liệt kê file" được trả lời từ metadata mà không route sang node riêng và không tốn thêm LLM call; retrieval vẫn chạy. System prompt nói rõ danh sách là **metadata**, không phải bằng chứng nội dung. Nhánh `workspace` cũ (node + intent + `build_workspace_answer`) đã bỏ; `core/scope.py:list_files` vẫn là nguồn dữ liệu.

**Cô lập hội thoại (IMP-003)**: state hai cấp — app-level (`scope`, `recent`, `excluded_docs`) và conversation-level (`conversations[conv_id]` với `messages`, `active_docs`, `primary_docs`, `last_used_docs`). `new_conversation()` tạo id mới rỗng; mỗi `/api/ask` mang `conversation_id` → `last_used_docs` **per-conversation**, không rò rỉ. `set_scope` reset chat đang mở + working set mọi chat (path thuộc folder cũ). **Graph không đọc `app_state`**: `main.ask` nạp theo `conv_id` rồi truyền vào `run_rag` (DI qua `RAGState`); node chỉ đọc `state`.

**Cấp độ 1 — chọn nguồn tường minh (UI)**: panel **Sources** (checkbox mỗi file). Bỏ tích → `/api/selection` (`excluded_docs`); web gửi `use_selection: true` → `/api/ask` tính `selected = tất cả − excluded` **trên server**, làm phạm vi, **ưu tiên hơn router**. Cờ phân biệt "không lọc" với "bỏ hết": bỏ hết → **No-Context / Notes Only**, **không** fallback toàn folder. Mặc định "all" → không lọc. Lưu trong state; reset khi đổi folder.

**No-Context / Notes Only**: khi mọi nguồn Off, `/api/ask` **không gọi router**, không gửi Document Cards; gọi `answer_without_context()` với system prompt `NO_CONTEXT_SYSTEM`. Model chỉ dùng: lịch sử, notes đang mở, **tên file** (metadata), kiến thức chung. Câu hỏi cần nội dung tài liệu → xin user bật ≥1 nguồn (không bịa); kiến thức chung → nhắc "chưa bật tài liệu"; chat vẫn trả lời tự nhiên.

**Cấp độ 2a — Contextual Chunk Headers**: mỗi chunk gắn header `[Document: <file> | Section: <breadcrumb>]` **trước khi embed**; breadcrumb **tối đa 3 bậc** từ cây canonical (không `**`/hậu tố `(Table)`). Payload thêm: `section_id` (`x1`, `x1.x2` — id định vị), `section_ancestors`, `section_titles`, `section_depths`, `section_number`, `section_title_clean`, `raw_heading`, `chunk_type`. Mỗi chunk còn mang `page` (số nguyên 1-indexed: trang PDF hoặc slide PPTX của đoạn đầu chunk; rỗng với định dạng không phân trang). `INDEX_VERSION` → `18`.

**Cấp độ 2b — Document Registry (thẻ căn cước)**: `capabilities/registry.py` dựng thẻ/file (`title`, `summary`, `keywords/entities`, `sections`), cache theo content-hash, lưu `data/index/registry/<root>.json`. Thẻ lưu **`outline_tree`** (`id`, `title`, `level`, `children`) và `sections` là text thụt cấp của cùng cây. `POST /api/sync` cập nhật `outline_tree` từ chunk vừa index (hoặc scroll Qdrant **một lần** nếu thiếu); chat đọc cây từ **RAM cache**, không scroll mỗi lượt. Endpoint `/api/registry`, `/api/card`, `POST /api/registry` (job). Mục đích: tìm file theo **nội dung** dù chunk không nêu tên file.

**Cấp độ 3 — LLM Turn Router (thay `classify_intent` + `_detect_docs`)**: MỘT call `capabilities/router.py` đưa query + history + **Document Cards** (`id | file_name | title | summary`) + **`current_docs`** cho model nhanh, nhận JSON `{intent, scope_mode, target_doc_ids, rewritten_queries}`. `scope_mode` phân biệt **lý do** phạm vi:
- `EXPLICIT_DOCS` → câu nêu/mô tả tài liệu → dùng `target_doc_ids`;
- `INHERIT_PREVIOUS` → follow-up, không nêu file mới → kế thừa `last_used_docs`;
- `GLOBAL_FOLDER` → tổng hợp cả folder / đổi chủ đề → `target = None`.

Chọn theo **nội dung** (file_name + title + summary). `rewritten_queries` (EXPLICIT/INHERIT) tách câu so sánh → multi-query. **Guardrail** `resolve_scope`: router nói `followup` mà quên docs → lấy `current_docs` (docs lượt trước, do `main.decide_turn` nạp từ `last_used_docs`); không bung toàn folder. `last_used_docs` lưu sau mỗi lượt, reset khi Clear/đổi folder. **Ưu tiên**: `path(s)` request → L1 → `scope_mode`/`resolve_scope` → `None`. Đã gỡ `_detect_docs`, `_DOC_*`, `_COMPARATIVE_WORDS`, `_has_contiguous_run`, `_quoted_spans`.

**Câu hỏi cấu trúc (Canonical Section Tree + On-demand read)**:
1. Ingestion sinh **positional path** mỗi heading: `section_id` (`x1`, `x1.x2`, …; trùng thêm `-2`), `section_ancestors`, `section_titles`, `section_depths`. Số mục in trên tài liệu được lưu riêng (`section_number`), **không** dùng để tạo id. Bảng dùng **cùng `section_id`** với mục chứa nó (khác `chunk_type=table`).
2. Thẻ lưu `outline_tree`; đọc từ **RAM cache**, không scroll Qdrant.
3. Không còn resolver chạy trước retrieve. Model đọc mục qua tool: `list_sections` (outline có id/số/title) để tìm id, rồi `read_section` (`section` = id, số, hoặc title). `match_section` trong `app/tools/builtin/section_match.py` khớp: exact id → exact number → exact title; mơ hồ/không có → trả lỗi kèm ứng viên. Đọc theo trang bằng `read_page(doc_id, pages)` — lọc payload `page` qua `retrieve.page_chunks` (PDF trang / PPTX slide, 1-indexed, cho phép trang không liên tiếp); định dạng không phân trang (DOCX/MD/HTML/TXT) trả redirect sang `list_sections`/`read_section`.
4. `section_chunks` lọc `section_ancestors` bằng `MatchAny`, phục vụ small-to-big và `read_section`: mục con → đúng nhánh (+ bảng); mục cha → **toàn cây con**; nhiều mục → `MatchAny(any=[x1, x2])`.
5. Trong `retrieve_node`, chỉ "Table N" được lock theo `table_number` (`locked_chunk_ids`) và đi thẳng qua score gate; phần còn lại vẫn qua `SCORE_THRESHOLD`. Không có `section_locked_chunk_ids`, `resolve_section`, `_looks_like_section_query`, `is_section_request`. Đã gỡ `MatchValue(section_heading)` và `heading_search`/`_heading_matches`.

**Small-to-big**: sau retrieval, mở rộng mỗi chunk trúng ra **cả mục của nó** (`section_chunks` exact, `include_descendants=False`) trước khi trả lời — fix "PDF có thông tin mà không trả lời được".

**Q&A local-first**: `/api/ask` mặc định `allow_external=false` → retrieval yếu trả lời trung thực, **không gửi query lên web**. Bật external (Tavily web search) khi `allow_external=true`.

**Tiến trình realtime (SSE)**: `/api/ask/stream` chạy đúng một lượt như `/api/ask` (dùng chung `decide_turn` + `_finish_turn`, không lưu câu trả lời hai lần) nhưng đẩy trạng thái qua Server-Sent Events trước khi có đáp án: `answer_node` → "Preparing context from the documents…", mỗi tool call một dòng (`_describe_tool_call`, tiếng Anh), rồi "Composing the answer…" (hoặc "Drafting the answer from the context…"). Cơ chế: `app/reasoning/streaming.py` — callback `emit(event, data)` truyền qua `run_rag(emit=…)`/`cap_ask`; node đọc emitter từ `contextvars` trong `answer_node` (`emit_status`), nên không đổi chữ ký node; luồng chạy trong thread nền (`stream_events`) và ghi frame vào queue có giới hạn, kèm heartbeat `: keep-alive` mỗi 15s. `done` mang nguyên body `/api/ask`; lỗi → event `error` rồi `done`. UI (`app.js: streamAsk`) đọc stream bằng `fetch` + `ReadableStream` (EventSource không gửi được JSON body) và cập nhật dòng "Đang…" tại chỗ. Đáp án vẫn về một lần trong `done` (không stream từng token), vì vòng tool cần kết quả trọn vẹn để quyết định có gọi tool tiếp hay không.

- `rag_graph` import **không bắt buộc** `TAVILY_API_KEY` (thiếu key chỉ trả lỗi mềm cho external search) → Q&A nội bộ chạy hoàn toàn bằng OpenRouter.
- Dev embedded Qdrant: tránh `--reload` (mỗi reload mở lại storage). `sources` rỗng → `POST /api/sync`. Ổn định hơn: bỏ `--reload` hoặc Qdrant server mode.
