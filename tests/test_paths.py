"""Tests for the central path settings (no hard-coded storage locations)."""

import unittest
from pathlib import Path

from app.core.config.paths import PathsSettings


class PathsSettingsTest(unittest.TestCase):
    def test_defaults_are_relative_paths(self):
        paths = PathsSettings()
        for value in (
            paths.data_dir,
            paths.docs_dir,
            paths.index_dir,
            paths.state_path,
            paths.eval_questions,
            paths.chunks_dir,
            paths.output_dir,
            paths.qdrant_path,
        ):
            self.assertIsInstance(value, Path)
            self.assertFalse(value.is_absolute())
        self.assertEqual(paths.qdrant_path, Path("output/qdrant_db"))
        self.assertEqual(paths.eval_questions, Path("data/eval/questions.json"))

    def test_custom_data_dir_moves_every_default_subdirectory(self):
        paths = PathsSettings(data_dir=Path("elsewhere"))
        self.assertEqual(paths.docs_dir, Path("elsewhere/docs"))
        self.assertEqual(paths.index_dir, Path("elsewhere/index"))
        self.assertEqual(paths.eval_questions, Path("elsewhere/eval/questions.json"))
        self.assertEqual(paths.chunks_dir, Path("elsewhere/chunks"))
        # Output/qdrant stay at the top level: they are not under data_dir.
        self.assertEqual(paths.output_dir, Path("output"))

    def test_explicit_subdirectory_wins_over_data_dir(self):
        paths = PathsSettings(data_dir=Path("elsewhere"), index_dir=Path("custom/index"))
        self.assertEqual(paths.index_dir, Path("custom/index"))
        self.assertEqual(paths.docs_dir, Path("elsewhere/docs"))

    def test_store_falls_back_to_paths_qdrant_path(self):
        from app.core.config.store import StoreSettings

        store = StoreSettings()
        self.assertEqual(store.qdrant_path, PathsSettings().qdrant_path)

    def test_store_explicit_qdrant_path_overrides_default(self):
        from app.core.config.store import StoreSettings

        store = StoreSettings(qdrant_path=Path("custom/qdrant"))
        self.assertEqual(store.qdrant_path, Path("custom/qdrant"))


if __name__ == "__main__":
    unittest.main()
