"""Tests for the raw image store reader, hydration and the image tools."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.ingestion.raw_assets import image_id_for, read_raw_image
from app.reasoning.formatting import format_context
from app.tools import ToolContext
from app.tools.builtin.image_tools import (
    InspectImageArgs,
    hydrate_image_stubs,
    inspect_image_handler,
    view_image,
)
from app.tools.registry import execute_tool

FILE_ID = "e" * 32


def _write_manifest(out_dir: Path, assets: list[dict]) -> None:
    target = out_dir / "images" / FILE_ID
    target.mkdir(parents=True, exist_ok=True)
    (target / "manifest.json").write_text(
        json.dumps({"file_id": FILE_ID, "assets": assets}), encoding="utf-8"
    )


def _asset(name: str) -> dict:
    return {
        "asset_id": Path(name).stem,
        "file_name": name,
        "path": f"images/{FILE_ID}/{name}",
        "image_path": f"images/{FILE_ID}/{name}",
        "width": 640,
        "height": 480,
        "page": 4,
        "caption": "Figure 3: Architecture",
    }


def _image_chunk(image_id: str, image_path: str) -> dict:
    return {
        "chunk_id": "chunk:9",
        "chunk_type": "image_stub",
        "asset_id": image_id,
        "asset_path": image_path,
        "caption": "Figure 3: Architecture",
        "text": f"[IMAGE STUB | ID: {image_id} | Path: {image_path}]\nCaption: Figure 3: Architecture",
        "title": "doc",
        "url": "doc.md",
        "section_titles": ["Overview"],
        "section_heading": "Overview",
        "score": 0.4,
    }


class ReadRawImageTest(unittest.TestCase):
    def test_reads_by_image_id_and_adds_abs_path(self):
        image_id = image_id_for(FILE_ID, "s0", 0)
        name = f"{image_id}.png"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "assets"
            _write_manifest(out_dir, [_asset(name)])
            img = out_dir / "images" / FILE_ID / name
            img.parent.mkdir(parents=True, exist_ok=True)
            img.write_bytes(b"\x89PNG")

            record = read_raw_image(image_id, out_dir=out_dir)
            self.assertIsNotNone(record)
            self.assertEqual(record["abs_path"], str(img))

    def test_reads_by_image_path(self):
        image_id = image_id_for(FILE_ID, "s1", 1)
        name = f"{image_id}.png"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "assets"
            _write_manifest(out_dir, [_asset(name)])
            record = read_raw_image(
                image_path=f"images/{FILE_ID}/{name}", out_dir=out_dir
            )
            self.assertIsNotNone(record)
            self.assertEqual(record["file_name"], name)

    def test_missing_manifest_returns_none(self):
        self.assertIsNone(read_raw_image(image_id_for(FILE_ID, "s0", 0)))

    def test_chunk_id_resolves_via_kept_asset_ordinal(self):
        # Chunk ids and manifest asset_ids differ, so the id must map through the
        # kept-asset index ``n`` in ``<file>_<section>_p<n>``.
        name = "pdf-p0004-00-deadbeef00.png"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "assets"
            _write_manifest(out_dir, [_asset("pdf-p0003-00-aaaaaaaaaa.png"), _asset(name)])
            record = read_raw_image(image_id_for(FILE_ID, "s0", 1), out_dir=out_dir)
        self.assertIsNotNone(record)
        self.assertEqual(record["file_name"], name)


class ImageHydrationTest(unittest.TestCase):
    def test_hydration_annotates_stub_with_stored_file(self):
        image_id = image_id_for(FILE_ID, "s0", 0)
        name = f"{image_id}.png"
        image_path = f"images/{FILE_ID}/{name}"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "assets"
            _write_manifest(out_dir, [_asset(name)])
            chunks = hydrate_image_stubs(
                [_image_chunk(image_id, image_path)], out_dir=out_dir
            )
        self.assertTrue(chunks[0].get("image_resolved"))
        self.assertIn("Figure 3: Architecture", chunks[0]["text"])
        self.assertIn("Page: 4", chunks[0]["text"])
        self.assertIn("640x480", chunks[0]["text"])

    def test_unresolved_image_keeps_the_stub(self):
        chunk = _image_chunk(image_id_for(FILE_ID, "s0", 0), "images/x/y.png")
        with tempfile.TemporaryDirectory() as tmp:
            chunks = hydrate_image_stubs([chunk], out_dir=Path(tmp) / "assets")
        self.assertEqual(chunks[0]["text"], chunk["text"])
        self.assertNotIn("image_resolved", chunks[0])

    def test_non_image_chunks_are_untouched(self):
        chunk = {"chunk_type": "text", "text": "hello"}
        self.assertEqual(hydrate_image_stubs([chunk]), [chunk])

    def test_hydrated_context_contains_the_figure_block(self):
        image_id = image_id_for(FILE_ID, "s0", 0)
        name = f"{image_id}.png"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "assets"
            _write_manifest(out_dir, [_asset(name)])
            chunks = hydrate_image_stubs(
                [_image_chunk(image_id, f"images/{FILE_ID}/{name}")], out_dir=out_dir
            )
        self.assertIn("[Image available", format_context(chunks))


class ViewImageToolTest(unittest.TestCase):
    def test_rejects_invalid_ids(self):
        self.assertIsNone(view_image("../../etc/passwd"))
        self.assertIsNone(view_image(""))

    def test_views_a_stored_image(self):
        image_id = image_id_for(FILE_ID, "s0", 0)
        name = f"{image_id}.png"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "assets"
            _write_manifest(out_dir, [_asset(name)])
            record = view_image(image_id, out_dir=out_dir)
        self.assertEqual(record["asset_id"], image_id)


class ListImagesToolTest(unittest.TestCase):
    def test_lists_figures_from_document_cards(self):
        cards = [
            {
                "path": "doc.md",
                "file_name": "doc.md",
                "images": [
                    {
                        "image_id": image_id_for(FILE_ID, "s0", 0),
                        "section_id": "s0",
                        "caption": "Figure 3: Architecture",
                        "image_path": f"images/{FILE_ID}/a.png",
                    }
                ],
            }
        ]
        with patch("app.capabilities.registry.list_cards", return_value=cards):
            output = execute_tool(
                "list_images",
                "{}",
                ToolContext(scope_dir="/tmp/scope"),
            )
        payload = json.loads(output)
        self.assertEqual(payload["count"], 1)
        entry = payload["images"][0]
        self.assertEqual(entry["asset_id"], image_id_for(FILE_ID, "s0", 0))
        self.assertEqual(entry["caption"], "Figure 3: Architecture")

    def test_no_scope_lists_nothing(self):
        output = execute_tool("list_images", "{}", ToolContext())
        payload = json.loads(output)
        self.assertEqual(payload["count"], 0)

    def test_long_captions_are_clipped_to_stay_parseable(self):
        long_caption = "Figure 9: " + ("very long caption " * 100)
        cards = [
            {
                "path": "doc.md",
                "file_name": "doc.md",
                "images": [
                    {
                        "image_id": image_id_for(FILE_ID, "s0", i),
                        "section_id": "s0",
                        "caption": long_caption,
                        "image_path": f"images/{FILE_ID}/{i}.png",
                    }
                    for i in range(12)
                ],
            }
        ]
        with patch("app.capabilities.registry.list_cards", return_value=cards):
            output = execute_tool(
                "list_images", "{}", ToolContext(scope_dir="/tmp/scope")
            )
        # Must stay valid JSON (not truncated mid-string by the output cap).
        payload = json.loads(output)
        self.assertEqual(payload["count"], 12)
        self.assertEqual(payload["total"], 12)
        self.assertEqual(payload["remaining"], 0)
        for entry in payload["images"]:
            self.assertLessEqual(len(entry["caption"]), 200)

    def test_every_figure_is_listed_not_capped(self):
        cards = [
            {
                "path": "doc.md",
                "file_name": "doc.md",
                "images": [
                    {
                        "image_id": image_id_for(FILE_ID, "s0", i),
                        "section_id": "s0",
                        "caption": f"Figure {i}",
                        "image_path": f"images/{FILE_ID}/{i}.png",
                    }
                    for i in range(30)
                ],
            }
        ]
        with patch("app.capabilities.registry.list_cards", return_value=cards):
            payload = json.loads(
                execute_tool(
                    "list_images", "{}", ToolContext(scope_dir="/tmp/scope")
                )
            )
        self.assertEqual(payload["total"], 30)
        self.assertEqual(payload["count"], 30)
        self.assertEqual(payload["remaining"], 0)

    def test_pages_with_offset_and_limit(self):
        cards = [
            {
                "path": "doc.md",
                "file_name": "doc.md",
                "images": [
                    {
                        "image_id": image_id_for(FILE_ID, "s0", i),
                        "section_id": "s0",
                        "caption": f"Figure {i}",
                        "image_path": f"images/{FILE_ID}/{i}.png",
                    }
                    for i in range(30)
                ],
            }
        ]
        with patch("app.capabilities.registry.list_cards", return_value=cards):
            page = json.loads(
                execute_tool(
                    "list_images",
                    '{"offset": 25, "limit": 10}',
                    ToolContext(scope_dir="/tmp/scope"),
                )
            )
        self.assertEqual(page["total"], 30)
        self.assertEqual(page["count"], 5)
        self.assertEqual(page["remaining"], 0)
        self.assertEqual(page["images"][0]["caption"], "Figure 25")

    def test_filters_to_the_documents_in_scope(self):
        def card(path, count):
            return {
                "path": path,
                "file_name": path,
                "images": [
                    {
                        "image_id": image_id_for(FILE_ID, "s0", i),
                        "section_id": "s0",
                        "caption": f"{path} figure {i}",
                        "image_path": f"images/{FILE_ID}/{path}-{i}.png",
                    }
                    for i in range(count)
                ],
            }

        cards = [card("a.pdf", 5), card("b.pdf", 4)]
        with patch("app.capabilities.registry.list_cards", return_value=cards):
            payload = json.loads(
                execute_tool(
                    "list_images",
                    "{}",
                    ToolContext(
                        scope_dir="/tmp/scope", extra={"doc_paths": ["b.pdf"]}
                    ),
                )
            )
        self.assertEqual(payload["total"], 4)
        self.assertNotIn("a.pdf", {entry["path"] for entry in payload["images"]})
        self.assertEqual({entry["path"] for entry in payload["images"]}, {"b.pdf"})

    def test_registry_advertises_list_images(self):
        from app.tools.registry import get_openai_tools

        names = [tool["function"]["name"] for tool in get_openai_tools()]
        self.assertIn("list_images", names)


class InspectImageToolTest(unittest.TestCase):
    def _stored(self, tmp: str) -> tuple[Path, str]:
        image_id = image_id_for(FILE_ID, "s0", 0)
        name = f"{image_id}.png"
        out_dir = Path(tmp) / "assets"
        _write_manifest(out_dir, [_asset(name)])
        img = out_dir / "images" / FILE_ID / name
        img.write_bytes(b"\x89PNG")
        return out_dir, image_id

    def test_describes_a_stored_image_via_vlm(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, image_id = self._stored(tmp)
            with patch(
                "app.tools.builtin.image_tools._describe_image",
                return_value="The chart shows accuracy rising from 40 to 72.",
            ) as mocked:
                result = inspect_image_handler(
                    InspectImageArgs(asset_id=image_id, question="accuracy"),
                    ToolContext(index_dir=Path(tmp)),
                )
        self.assertEqual(
            result["description"], "The chart shows accuracy rising from 40 to 72."
        )
        self.assertEqual(result["asset_id"], image_id)
        self.assertTrue(mocked.call_args.args[0].startswith("data:image/png;base64,"))
        self.assertIn("accuracy", mocked.call_args.args[1])

    def test_missing_image_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = inspect_image_handler(
                InspectImageArgs(asset_id=image_id_for(FILE_ID, "s0", 9)),
                ToolContext(index_dir=Path(tmp)),
            )
        self.assertIn("error", result)

    def test_vlm_failure_degrades_to_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, image_id = self._stored(tmp)
            with patch(
                "app.tools.builtin.image_tools._describe_image",
                side_effect=RuntimeError("all models failed"),
            ):
                result = inspect_image_handler(
                    InspectImageArgs(asset_id=image_id),
                    ToolContext(index_dir=Path(tmp)),
                )
        self.assertIn("error", result)

    def test_registry_dispatches_inspect_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, image_id = self._stored(tmp)
            with patch(
                "app.tools.builtin.image_tools._describe_image",
                return_value="A box named Encoder.",
            ):
                output = execute_tool(
                    "inspect_image",
                    json.dumps({"asset_id": image_id}),
                    ToolContext(index_dir=Path(tmp)),
                )
        self.assertIn("Encoder", output)


if __name__ == "__main__":
    unittest.main()
