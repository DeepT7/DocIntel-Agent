"""Tests for deterministic section matching and the section tools."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from app.tools.builtin.section_match import match_section
from app.tools import ToolContext
from app.tools.registry import execute_tool, get_openai_tools


def _sections() -> list[dict]:
    """Flattened outline shaped like ``flatten_sections`` output."""
    return [
        {"id": "s1", "title": "Introduction", "number": "1", "level": 1},
        {"id": "s4", "title": "Results", "number": "4", "level": 1},
        {"id": "s4.1", "title": "Dataset Statistics", "number": "4.1", "level": 2},
        {
            "id": "s4.2",
            "title": "Experimental Setup and Training",
            "number": "4.2",
            "level": 2,
        },
        {"id": "sA.1", "title": "Reproducibility", "number": "A.1", "level": 1},
        {"id": "sB", "title": "Setup Checklist", "number": "B", "level": 1},
    ]


def _tree() -> list[dict]:
    """Nested outline: s4 has two children, everything else is a leaf."""
    return [
        {
            "id": "s1",
            "title": "Introduction",
            "number": "1",
            "level": 1,
            "children": [],
        },
        {
            "id": "s4",
            "title": "Results",
            "number": "4",
            "level": 1,
            "children": [
                {
                    "id": "s4.1",
                    "title": "Dataset Statistics",
                    "number": "4.1",
                    "level": 2,
                    "children": [],
                },
                {
                    "id": "s4.2",
                    "title": "Experimental Setup and Training",
                    "number": "4.2",
                    "level": 2,
                    "children": [],
                },
            ],
        },
    ]


def _chunks(section_id: str, text: str) -> list[dict]:
    return [{"chunk_id": f"{section_id}:1", "section_id": section_id, "text": text}]


class MatchSectionTest(unittest.TestCase):
    def test_exact_id(self):
        result = match_section("s4.1", _sections())
        self.assertTrue(result["ok"])
        self.assertEqual(result["section"]["id"], "s4.1")
        self.assertEqual(result["match"], "id")

    def test_exact_number(self):
        result = match_section("4.1", _sections())
        self.assertTrue(result["ok"])
        self.assertEqual(result["section"]["id"], "s4.1")
        self.assertEqual(result["match"], "number")

    def test_letter_prefixed_number_is_not_collapsed(self):
        result = match_section("A.1", _sections())
        self.assertTrue(result["ok"])
        self.assertEqual(result["section"]["id"], "sA.1")

    def test_vietnamese_word_prefix(self):
        result = match_section("chương 4", _sections())
        self.assertTrue(result["ok"])
        self.assertEqual(result["section"]["id"], "s4")

    def test_cjk_prefix(self):
        result = match_section("第4章", _sections())
        self.assertTrue(result["ok"])
        self.assertEqual(result["section"]["id"], "s4")

    def test_parent_number_wins_over_child(self):
        result = match_section("4", _sections())
        self.assertTrue(result["ok"])
        self.assertEqual(result["section"]["id"], "s4")

    def test_number_absent_from_outline_is_not_found(self):
        # "5" is a measurement here: no section 5 exists, so nothing matches.
        result = match_section("5", _sections())
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "not_found")

    def test_measurement_with_dot_does_not_lock_wrong_section(self):
        # "2.0" is a version, not section 2.0 in this outline.
        result = match_section("version 2.0", _sections())
        self.assertFalse(result["ok"])

    def test_exact_title(self):
        result = match_section("Dataset Statistics", _sections())
        self.assertTrue(result["ok"])
        self.assertEqual(result["section"]["id"], "s4.1")
        self.assertEqual(result["match"], "title")

    def test_case_and_diacritic_insensitive_title(self):
        sections = [
            {"id": "s1", "title": "Thí Nghiệm", "number": "1", "level": 1},
        ]
        result = match_section("thi nghiem", sections)
        self.assertTrue(result["ok"])
        self.assertEqual(result["section"]["id"], "s1")

    def test_partial_title_is_not_guessed(self):
        # Substring matching was removed: a partial title is not_found, so the
        # model lists sections instead of the tool guessing.
        result = match_section("experimental setup", _sections())
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "not_found")

    def test_short_title_is_not_guessed(self):
        result = match_section("setup", _sections())
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "not_found")

    def test_unknown_has_no_near_list(self):
        result = match_section("xyz", _sections())
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "not_found")
        self.assertNotIn("near", result)

    def test_empty_reference(self):
        result = match_section("   ", _sections())
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "empty")

    def test_no_sections(self):
        result = match_section("4.1", [])
        self.assertFalse(result["ok"])

    def test_ambiguous_entries_carry_breadcrumb_and_has_number(self):
        sections = [
            {"id": "x1", "title": "Report", "number": "1", "level": 1},
            {"id": "x2", "title": "Other", "number": "1", "level": 1},
        ]
        result = match_section("1", sections)
        self.assertEqual(result["error"], "ambiguous")
        for candidate in result["candidates"]:
            self.assertIn("breadcrumb", candidate)
            self.assertIn("has_number", candidate)
            self.assertTrue(candidate["has_number"])

    def test_unnumbered_section_reports_has_number_false(self):
        sections = [
            {
                "id": "s1",
                "title": "Dữ liệu đầu vào",
                "number": "",
                "level": 2,
                "breadcrumb": "Báo cáo > Dữ liệu đầu vào",
            }
        ]
        result = match_section("Dữ liệu đầu vào", sections)
        self.assertTrue(result["ok"])
        self.assertFalse(result["section"]["has_number"])
        self.assertEqual(
            result["section"]["breadcrumb"], "Báo cáo > Dữ liệu đầu vào"
        )

    def test_successful_match_carries_breadcrumb(self):
        result = match_section("4.2", _sections())
        self.assertTrue(result["ok"])
        self.assertIn("breadcrumb", result["section"])


class FlattenBreadcrumbTest(unittest.TestCase):
    def test_breadcrumb_joins_ancestors(self):
        from app.core.sections import flatten_sections

        flat = flatten_sections(_tree())
        by_id = {item["id"]: item for item in flat}
        self.assertEqual(by_id["s1"]["breadcrumb"], "Introduction")
        self.assertEqual(by_id["s4.1"]["breadcrumb"], "Results > Dataset Statistics")

    def test_unnumbered_child_inherits_parent_number(self):
        from app.core.sections import build_section_tree

        chunks = [
            {
                "section_ancestors": ["x1", "x1.x2"],
                "section_titles": ["Report", "2. Method"],
                "section_depths": [1, 2],
                "section_numbers": ["", "2"],
                "text": "a",
            },
            {
                "section_ancestors": ["x1", "x1.x2", "x1.x2.x1"],
                "section_titles": ["Report", "2. Method", "Details"],
                "section_depths": [1, 2, 3],
                "section_numbers": ["", "2", ""],
                "text": "b",
            },
        ]
        tree = build_section_tree(chunks)
        node = tree[0]["children"][0]["children"][0]
        self.assertEqual(node["title"], "Details")
        # Unnumbered child gets the parent's number plus its own position.
        self.assertEqual(node["number"], "2.1")

    def test_unnumbered_top_level_stays_empty(self):
        from app.core.sections import build_section_tree

        chunks = [
            {
                "section_ancestors": ["x1"],
                "section_titles": ["Report"],
                "section_depths": [1],
                "section_numbers": [""],
                "text": "a",
            }
        ]
        tree = build_section_tree(chunks)
        self.assertEqual(tree[0]["number"], "")



class SectionToolsSchemaTest(unittest.TestCase):
    def test_tools_are_advertised(self):
        names = [tool["function"]["name"] for tool in get_openai_tools()]
        self.assertIn("list_sections", names)
        self.assertIn("read_section", names)

    def test_read_section_requires_section_only(self):
        spec = next(
            t for t in get_openai_tools() if t["function"]["name"] == "read_section"
        )
        params = spec["function"]["parameters"]
        self.assertIn("section", params["required"])
        self.assertNotIn("doc", params["required"])


class SectionToolsHandlerTest(unittest.TestCase):
    def setUp(self):
        self.ctx = ToolContext(scope_dir=None, extra={"doc_paths": ["doc.md"]})

    def _outline(self):
        return {"title": "doc", "tree": _tree()}

    def test_list_sections_returns_outline(self):
        with patch(
            "app.tools.builtin.section_tools.document_outline",
            return_value=self._outline(),
        ):
            out = execute_tool("list_sections", {"doc": "doc.md"}, self.ctx)
        self.assertIn("Introduction", out)
        self.assertIn("s4.1", out)

    def test_unknown_document_is_reported(self):
        with patch(
            "app.tools.builtin.section_tools.document_outline",
            return_value=self._outline(),
        ):
            out = execute_tool("list_sections", {"doc": "other.md"}, self.ctx)
        self.assertIn("Document not found", out)

    def test_read_section_full(self):
        with patch(
            "app.tools.builtin.section_tools.document_outline",
            return_value=self._outline(),
        ), patch(
            "app.tools.builtin.section_tools.section_chunks",
            return_value=_chunks("s4.1", "Short body."),
        ):
            out = execute_tool(
                "read_section", {"section": "4.1", "doc": "doc.md"}, self.ctx
            )
        self.assertIn('"mode": "full"', out)
        self.assertIn("Short body.", out)

    def test_read_section_over_budget_returns_outline_mode(self):
        big = "x" * 20000
        with patch(
            "app.tools.builtin.section_tools.document_outline",
            return_value=self._outline(),
        ), patch(
            "app.tools.builtin.section_tools.section_chunks",
            return_value=_chunks("s4", big),
        ):
            out = execute_tool(
                "read_section", {"section": "4", "doc": "doc.md"}, self.ctx
            )
        self.assertIn('"mode": "outline"', out)
        self.assertIn("s4.1", out)
        self.assertIn("s4.2", out)
        self.assertLess(len(out), 16000)

    def test_read_section_leaf_over_budget_is_truncated(self):
        big = "y" * 20000
        with patch(
            "app.tools.builtin.section_tools.document_outline",
            return_value=self._outline(),
        ), patch(
            "app.tools.builtin.section_tools.section_chunks",
            return_value=_chunks("s1", big),
        ):
            out = execute_tool(
                "read_section", {"section": "1", "doc": "doc.md"}, self.ctx
            )
        self.assertIn('"mode": "truncated"', out)
        self.assertIn('"truncated": true', out)

    def test_read_section_ambiguous_reports_candidates(self):
        with patch(
            "app.tools.builtin.section_tools.document_outline",
            return_value=self._outline(),
        ):
            out = execute_tool(
                "read_section", {"section": "xyz", "doc": "doc.md"}, self.ctx
            )
        self.assertIn("not_found", out)

    def test_leaf_truncation_offers_next_offset_and_resumes(self):
        big = "\n".join(f"line {i} " + "y" * 80 for i in range(400))
        with patch(
            "app.tools.builtin.section_tools.document_outline",
            return_value=self._outline(),
        ), patch(
            "app.tools.builtin.section_tools.section_chunks",
            return_value=_chunks("s1", big),
        ):
            first = json.loads(
                execute_tool("read_section", {"section": "1", "doc": "doc.md"}, self.ctx)
            )
            self.assertTrue(first["truncated"])
            self.assertIn("next_offset", first)
            offset = first["next_offset"]

            second = json.loads(
                execute_tool(
                    "read_section",
                    {"section": "1", "doc": "doc.md", "offset": offset},
                    self.ctx,
                )
            )
        self.assertEqual(second["offset"], offset)
        # The continuation must not restart from the beginning.
        self.assertNotEqual(second["text"], first["text"])
        self.assertFalse(second["text"].startswith("line 0 "))

    def test_offset_past_end_returns_empty_full(self):
        with patch(
            "app.tools.builtin.section_tools.document_outline",
            return_value=self._outline(),
        ), patch(
            "app.tools.builtin.section_tools.section_chunks",
            return_value=_chunks("s4.1", "short"),
        ):
            out = json.loads(
                execute_tool(
                    "read_section",
                    {"section": "4.1", "doc": "doc.md", "offset": 999},
                    self.ctx,
                )
            )
        self.assertFalse(out["truncated"])
        self.assertEqual(out["text"], "")


class ContextSectionIdTest(unittest.TestCase):
    def test_source_header_includes_section_id(self):
        from app.reasoning.formatting import format_context

        text = format_context(
            [
                {
                    "title": "doc",
                    "url": "doc.md",
                    "section_id": "x1.x2",
                    "section_title_clean": "Method",
                    "section_titles": ["Report", "Method"],
                    "score": 0.5,
                    "text": "body",
                }
            ]
        )
        self.assertIn("Section id: x1.x2", text)

    def test_source_header_includes_section_number_when_present(self):
        from app.reasoning.formatting import format_context

        text = format_context(
            [
                {
                    "title": "doc",
                    "url": "doc.md",
                    "section_id": "x1.x2",
                    "section_number": "2",
                    "section_title_clean": "Mô thức IRAC",
                    "score": 0.5,
                    "text": "body",
                }
            ]
        )
        self.assertIn("Section number: 2", text)

    def test_unnumbered_source_omits_number_line(self):
        from app.reasoning.formatting import format_context

        text = format_context(
            [
                {
                    "title": "doc",
                    "url": "doc.md",
                    "section_id": "x1.x1.x1",
                    "section_number": "",
                    "score": 0.5,
                    "text": "body",
                }
            ]
        )
        self.assertNotIn("Section number:", text)


class SectionTruncationNoteTest(unittest.TestCase):
    def _chunk(self, cid, section_id="s4"):
        return {
            "chunk_id": cid,
            "path": "doc.md",
            "section_id": section_id,
            "text": f"body {cid}",
        }

    def test_complete_section_has_no_marker(self):
        from app.reasoning.answer_nodes import _expand_to_sections

        chunks = [self._chunk("s4:1")]
        siblings = [self._chunk("s4:1"), self._chunk("s4:2")]
        with patch(
            "app.reasoning.answer_nodes.section_chunks", return_value=siblings
        ):
            out = _expand_to_sections(chunks, None, per_section=4, max_chunks=16)
        self.assertFalse(any(c.get("section_truncated") for c in out))
        self.assertNotIn("partially shown", " ".join(c["text"] for c in out))

    def test_truncated_section_is_marked(self):
        from app.reasoning.answer_nodes import _expand_to_sections

        chunks = [self._chunk("s4:1")]
        # More siblings than the per-section cap: the section is clipped.
        siblings = [self._chunk(f"s4:{i}") for i in range(1, 7)]
        with patch(
            "app.reasoning.answer_nodes.section_chunks", return_value=siblings
        ):
            out = _expand_to_sections(chunks, None, per_section=2, max_chunks=16)
        joined = "\n".join(c["text"] for c in out)
        self.assertIn("[Section s4 partially shown", joined)
        self.assertIn("read_section", joined)
        self.assertTrue(any(c.get("section_truncated") for c in out))


class SectionIdGenerationTest(unittest.TestCase):
    """The id must be a pure positional path, never a mix of ``s`` and ``x``."""

    def _ids(self, headings):
        from app.ingestion.chunking import _section_for_heading

        stack, used, top, out = [], set(), 0, []
        for text, level in headings:
            node, top = _section_for_heading(
                stack, {"text": text, "level": level}, used, top
            )
            while stack and stack[-1]["raw_level"] >= level:
                stack.pop()
            stack.append(node)
            out.append((node["id"], node["number"]))
        return out

    def test_numbered_document_uses_positional_ids(self):
        ids = self._ids(
            [
                ("Tài liệu", 1),
                ("1. Mở đầu", 2),
                ("1.1 Lý do", 3),
                ("1.2 Mục tiêu", 3),
                ("2. Phương pháp", 2),
            ]
        )
        self.assertEqual(
            [sid for sid, _ in ids],
            ["x1", "x1.x1", "x1.x1.x1", "x1.x1.x2", "x1.x2"],
        )

    def test_no_id_starts_with_s_number(self):
        ids = self._ids([("Tài liệu", 1), ("1. Mở đầu", 2), ("1.1 Lý do", 3)])
        for sid, _ in ids:
            self.assertTrue(sid.startswith("x"), sid)

    def test_repeated_and_skipped_numbers_stay_unique(self):
        ids = self._ids(
            [
                ("Báo cáo", 1),
                ("1. Một", 2),
                ("3. Ba", 2),
                ("3. Ba lần nữa", 2),
                ("7. Bảy", 2),
            ]
        )
        self.assertEqual(len({sid for sid, _ in ids}), len(ids))
        self.assertEqual(
            [sid for sid, _ in ids], ["x1", "x1.x1", "x1.x2", "x1.x3", "x1.x4"]
        )

    def test_child_number_never_leaks_into_parent_path(self):
        # "4." under "2." used to produce a stray s-id; it must stay positional.
        ids = self._ids([("Tài liệu", 1), ("2. Cha", 2), ("4. Con lệch", 3)])
        self.assertEqual(
            [sid for sid, _ in ids], ["x1", "x1.x1", "x1.x1.x1"]
        )
        self.assertEqual([num for _, num in ids], ["", "2", "4"])

    def test_same_number_at_top_level_gives_distinct_ids(self):
        ids = self._ids([("1. Phần A", 1), ("1. Phần B", 1)])
        self.assertEqual([sid for sid, _ in ids], ["x1", "x2"])
        self.assertEqual([num for _, num in ids], ["1", "1"])


if __name__ == "__main__":
    unittest.main()
