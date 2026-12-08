"""Filesystem paths and the persisted app-state location.

All storage locations are declared here; move them via ``DOCINTEL_PATHS__DATA_DIR``.
"""

from pathlib import Path

from pydantic import Field, model_validator

from .base import ConfigGroup


class PathsSettings(ConfigGroup):
    data_dir: Path = Path("data")
    docs_dir: Path = Field(default=Path("data/docs"))
    index_dir: Path = Field(default=Path("data/index"))
    state_path: Path = Path("data/app_state.json")

    # Evaluation harness inputs/outputs (dev tooling, not the runtime index).
    eval_questions: Path = Field(default=Path("data/eval/questions.json"))
    chunks_dir: Path = Field(default=Path("data/chunks"))
    output_dir: Path = Path("output")
    # Embedded Qdrant storage folder (used when ``store.qdrant_url`` is empty).
    qdrant_path: Path = Field(default=Path("output/qdrant_db"))

    @model_validator(mode="after")
    def _derive_subdirectories(self) -> "PathsSettings":
        """Follow a custom ``data_dir`` for docs/index unless set explicitly."""
        if self.data_dir != Path("data"):
            if self.docs_dir == Path("data/docs"):
                self.docs_dir = self.data_dir / "docs"
            if self.index_dir == Path("data/index"):
                self.index_dir = self.data_dir / "index"
            if self.eval_questions == Path("data/eval/questions.json"):
                self.eval_questions = self.data_dir / "eval" / "questions.json"
            if self.chunks_dir == Path("data/chunks"):
                self.chunks_dir = self.data_dir / "chunks"
        return self
