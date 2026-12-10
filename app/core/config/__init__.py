"""Central configuration package.

The typed settings tree is the source of truth (``settings.<group>.<field>``),
overridable via the ``DOCINTEL_`` env with ``__`` nesting. The flat ``UPPER_CASE``
names below are a backward-compatibility facade mirroring ``settings``.
"""

from .settings import Settings

# The single composed instance read by the application.
settings = Settings()

# --------------------------------------------------------------------------- #
# Backward-compatible flat aliases (existing imports). Prefer `settings.*`.
# --------------------------------------------------------------------------- #
# Paths & data
DOCS_DIR = settings.paths.docs_dir
INDEX_DIR = settings.paths.index_dir
ASSETS_DIR = INDEX_DIR / "assets"
STATE_PATH = settings.paths.state_path

# Ingestion & chunking
CHUNK_TARGET_CHARS = settings.ingestion.chunk_target_chars
CHUNK_MAX_CHARS = settings.ingestion.chunk_max_chars
SUPPORTED_EXTENSIONS = settings.ingestion.supported_extensions
INDEX_VERSION = settings.ingestion.index_version
UPSERT_BATCH_SIZE = settings.ingestion.upsert_batch_size
CACHE_PRUNE_RATIO = settings.ingestion.cache_prune_ratio
CACHE_PRUNE_MIN_EXTRA = settings.ingestion.cache_prune_min_extra
SCOPE_TTL_DAYS = settings.ingestion.scope_ttl_days
ASSET_MIN_BYTES = settings.ingestion.asset_min_bytes
ASSET_MIN_WIDTH = settings.ingestion.asset_min_width
ASSET_MIN_HEIGHT = settings.ingestion.asset_min_height
ASSET_MIN_AREA = settings.ingestion.asset_min_area
ASSET_MAX_ASPECT_RATIO = settings.ingestion.asset_max_aspect_ratio
ASSET_MIN_INK_RATIO = settings.ingestion.asset_min_ink_ratio
ASSET_PDF_DPI = settings.ingestion.asset_pdf_dpi
ASSET_PDF_MIN_DISPLAY = settings.ingestion.asset_pdf_min_display
ASSET_PDF_MIN_DISPLAY_AREA = settings.ingestion.asset_pdf_min_display_area
ASSET_OFFICE_MIN_DISPLAY = settings.ingestion.asset_office_min_display
ASSET_OFFICE_MIN_DISPLAY_AREA = settings.ingestion.asset_office_min_display_area
ASSET_REPEAT_COUNT = settings.ingestion.asset_repeat_count
ASSET_REPEAT_MAX_AREA = settings.ingestion.asset_repeat_max_area
BREADCRUMB_MAX_DEPTH = settings.ingestion.breadcrumb_max_depth
OUTLINE_VERSION = settings.ingestion.outline_version
WATCH_ENABLED = settings.ingestion.watch_enabled
WATCH_DEBOUNCE_SECONDS = settings.ingestion.watch_debounce_seconds
WATCH_POLL_SECONDS = settings.ingestion.watch_poll_seconds
WORKER_MAX_SETTLE_MULTIPLIER = settings.ingestion.worker_max_settle_multiplier
TABLE_MAX_ROW_KEYS = settings.ingestion.table_max_row_keys
CONTENT_MAX_BYTES = settings.ingestion.content_max_bytes

# Embeddings
OPENROUTER_BASE_URL = settings.embeddings.openrouter_base_url
OPENROUTER_EMBEDDING_MODEL = settings.embeddings.openrouter_model
EMBEDDING_DIM = settings.embeddings.dim
EMBED_BATCH_SIZE = settings.embeddings.batch_size
EMBED_MAX_RETRIES = settings.embeddings.max_retries
EMBED_BASE_DELAY = settings.embeddings.base_delay
EMBED_REQUEST_TIMEOUT = settings.embeddings.request_timeout
RETRYABLE_STATUS_CODES = settings.embeddings.retryable_status_codes

# Qdrant / vector store
QDRANT_URL = settings.store.qdrant_url
QDRANT_PATH = settings.store.qdrant_path
QDRANT_COLLECTION = settings.store.collection
DENSE_VECTOR_NAME = settings.store.dense_vector_name
SPARSE_VECTOR_NAME = settings.store.sparse_vector_name
SPARSE_MODEL = settings.store.sparse_model
HYBRID_PREFETCH_LIMIT = settings.store.hybrid_prefetch_limit
SCROLL_PAGE_SIZE = settings.store.scroll_page_size
SCROLL_PAGE_SIZE_LARGE = settings.store.scroll_page_size_large
STORE_OPEN_RETRIES = settings.store.open_retries
STORE_OPEN_RETRY_DELAY = settings.store.open_retry_delay

# Retrieval
DEFAULT_TOP_K = settings.retrieval.default_top_k
ASK_TOP_K = settings.retrieval.ask_top_k
FETCH_MULTIPLIER = settings.retrieval.fetch_multiplier
FETCH_MIN_EXTRA = settings.retrieval.fetch_min_extra
REFERENCE_PENALTY = settings.retrieval.reference_penalty
SECTION_CHUNKS_LIMIT = settings.retrieval.section_chunks_limit
TABLE_LOOKUP_LIMIT = settings.retrieval.table_lookup_limit
KEYWORD_SEARCH_LIMIT = settings.retrieval.keyword_search_limit
REFERENCE_MIN_TEXT = settings.retrieval.reference_min_text
REFERENCE_DENSITY_WINDOW = settings.retrieval.reference_density_window
REFERENCE_DENSITY_THRESHOLD = settings.retrieval.reference_density_threshold

# Models & generation
OPENROUTER_GENERATION_MODELS = settings.models.openrouter_generation_models
OPENROUTER_UTILITY_MODELS = settings.models.openrouter_utility_models
OPENROUTER_VISION_MODELS = settings.images.vision_models
OPENROUTER_CONTEXT_WINDOWS = settings.models.context_windows
DEFAULT_CONTEXT_WINDOW = settings.models.default_context_window
GENERATION_MAX_RETRIES = settings.generation.max_retries
GENERATION_TIMEOUT = settings.generation.timeout
GENERATION_BACKOFF_BASE = settings.generation.backoff_base
GENERATION_EMPTY_RETRY_DELAY = settings.generation.empty_retry_delay
MODEL_COOLDOWN_SECONDS = settings.generation.cooldown_seconds
CHARS_PER_TOKEN = settings.generation.chars_per_token
CONTEXT_RESERVE_TOKENS = settings.generation.context_reserve_tokens
STREAM_HEARTBEAT_SECONDS = settings.generation.stream_heartbeat_seconds
STREAM_MAX_QUEUED = settings.generation.stream_max_queued
MAX_TOKENS = settings.tokens.as_dict()
HISTORY_MAX_MESSAGES = settings.history.max_messages
HISTORY_MAX_MESSAGES_ROUTE = settings.history.max_messages_route
HISTORY_MAX_MESSAGES_CLASSIFY = settings.history.max_messages_classify

# Reasoning graph
MAX_SECTION_CHUNKS = settings.graph.max_section_chunks
SECTION_EXPAND_PER_SECTION = settings.graph.section_expand_per_section
SECTION_EXPAND_MAX_CHUNKS = settings.graph.section_expand_max_chunks
SECTION_READ_MAX_CHARS = settings.graph.section_read_max_chars
SECTION_LIST_TOOL_MAX_CHARS = settings.graph.section_list_tool_max_chars
SECTION_TOOL_MAX_CHARS = settings.graph.section_tool_max_chars
SECTION_INTRO_SHARE = settings.graph.section_intro_share
PAGE_READ_MAX_CHARS = settings.graph.page_read_max_chars
PAGE_TOOL_MAX_CHARS = settings.graph.page_tool_max_chars
PAGE_READ_MAX_PAGES = settings.graph.page_read_max_pages
IMAGE_TOOL_MAX_CHARS = settings.graph.image_tool_max_chars
KEYWORD_TOOL_MAX_CHARS = settings.graph.keyword_tool_max_chars
KEYWORD_SNIPPET_RADIUS = settings.graph.keyword_snippet_radius
DEFAULT_TOOL_MAX_CHARS = settings.graph.default_tool_max_chars
WEB_SEARCH_TOOL_MAX_CHARS = settings.web_search.tool_max_chars
SCORE_THRESHOLD = settings.graph.score_threshold
ROUTE_MAX_QUERIES = settings.graph.route_max_queries
TABLE_MAX_ROWS = settings.graph.table_max_rows
TABLE_MAX_CHARS = settings.graph.table_max_chars
TOOL_LOOP_MAX_ROUNDS = settings.graph.tool_loop_max_rounds
TOOL_RESULT_MAX_CHARS = settings.graph.tool_result_max_chars
INSIGHT_TOOL_MAX_CHARS = settings.graph.insight_tool_max_chars

# Capabilities
CARD_SINGLE_PASS_CHARS = settings.cards.single_pass_chars
CARD_MAX_KEYWORDS = settings.cards.max_keywords
CACHE_HASH_LEN = settings.cards.cache_hash_len
WORKSPACE_MAX_FILES = settings.workspace.max_files
FOLDER_PICKER_TIMEOUT_SECONDS = settings.workspace.folder_picker_timeout_seconds

# App state & sessions
MAX_RECENT = settings.state.max_recent
MAX_SESSION_MESSAGES = settings.state.max_session_messages
MAX_CONVERSATIONS = settings.state.max_conversations
DEFAULT_CONVERSATION = settings.state.default_conversation
PRIMARY_DOCS_MAX = settings.state.primary_docs_max
MAX_JOBS = settings.state.max_jobs
