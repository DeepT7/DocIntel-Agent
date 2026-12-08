"""The composed, typed settings tree, read from the ``DOCINTEL_`` environment."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .capabilities import (
    CardSettings,
    WorkspaceSettings,
)
from .embeddings import EmbeddingSettings
from .generation import (
    GenerationSettings,
    HistorySettings,
    ModelSettings,
    TokenSettings,
)
from .graph import GraphSettings
from .images import ImageSettings
from .ingestion import IngestionSettings
from .paths import PathsSettings
from .retrieval import RetrievalSettings
from .state import StateSettings
from .store import StoreSettings
from .websearch import WebSearchSettings


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCINTEL_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        frozen=True,
    )

    paths: PathsSettings = Field(default_factory=PathsSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    store: StoreSettings = Field(default_factory=StoreSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)

    models: ModelSettings = Field(default_factory=ModelSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    tokens: TokenSettings = Field(default_factory=TokenSettings)
    history: HistorySettings = Field(default_factory=HistorySettings)
    graph: GraphSettings = Field(default_factory=GraphSettings)

    web_search: WebSearchSettings = Field(default_factory=WebSearchSettings)
    images: ImageSettings = Field(default_factory=ImageSettings)

    cards: CardSettings = Field(default_factory=CardSettings)
    workspace: WorkspaceSettings = Field(default_factory=WorkspaceSettings)

    state: StateSettings = Field(default_factory=StateSettings)
