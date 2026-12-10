"""Tests for the ``read_page`` tool (deterministic; Qdrant mocked)."""

import unittest
from unittest.mock import patch

from app.tools import ToolContext
from app.tools.registry import execute_tool, get_tool


def _ctx(paths: list[str]) -> ToolContext:
    return ToolContext(index_dir=None, scope_dir="/docs", extra={"doc_paths": paths})


class ReadPageToolTest(unittest.TestCase):
    def test_registered(self):
        self.assertIsNotNone(get_tool("read_page"))

    def test_unpaginated_format_redirects(self):
        ctx = _ctx(["report.docx"])
        with patch("app.tools.builtin.page_tools._doc_paths", return_value=["report.docx"]):
            out = execute_tool(
                "read_page",
                {"doc_id": "report.docx", "pages": [1]},
                ctx,
            )
        self.assertIn("has no fixed page numbers", out)
        self.assertIn("read_section", out)
        self.assertIn("unpaginated_format", out)

    def test_document_not_found(self):
        ctx = _ctx(["a.pdf"])
        with patch("app.tools.builtin.page_tools._doc_paths", return_value=["a.pdf"]):
            out = execute_tool(
                "read_page",
                {"doc_id": "missing.pdf", "pages": [1]},
                ctx,
            )
        self.assertIn("Document not found", out)

    def test_pdf_reads_pages(self):
        ctx = _ctx(["paper.pdf"])
        chunks = [
            {"text": "Page 3 text", "page": 3},
            {"text": "Page 4 text", "page": 4},
        ]
        with patch("app.tools.builtin.page_tools._doc_paths", return_value=["paper.pdf"]), \
             patch("app.tools.builtin.page_tools.page_chunks", return_value=chunks) as spy:
            out = execute_tool(
                "read_page",
                {"doc_id": "paper.pdf", "pages": [3, 4]},
                ctx,
            )
        self.assertIn("Page 3 text", out)
        self.assertIn("Page 4 text", out)
        self.assertIn('"chunks": 2', out)
        spy.assert_called_once()
        _scope, _path, pages = spy.call_args.args[:3]
        self.assertEqual(pages, [3, 4])

    def test_scattered_pages_are_sorted_and_deduped(self):
        ctx = _ctx(["paper.pdf"])
        with patch("app.tools.builtin.page_tools._doc_paths", return_value=["paper.pdf"]), \
             patch("app.tools.builtin.page_tools.page_chunks", return_value=[]) as spy:
            execute_tool(
                "read_page",
                {"doc_id": "paper.pdf", "pages": [50, 3, 3, 50]},
                ctx,
            )
        spy.assert_called_once()
        _scope, _path, pages = spy.call_args.args[:3]
        self.assertEqual(pages, [3, 50])

    def test_empty_pages_hint(self):
        ctx = _ctx(["paper.pdf"])
        with patch("app.tools.builtin.page_tools._doc_paths", return_value=["paper.pdf"]), \
             patch("app.tools.builtin.page_tools.page_chunks", return_value=[]):
            out = execute_tool(
                "read_page",
                {"doc_id": "paper.pdf", "pages": [7]},
                ctx,
            )
        self.assertIn("No indexed content", out)
        self.assertIn('"pages": [7]', out)

    def test_no_valid_pages(self):
        ctx = _ctx(["paper.pdf"])
        with patch("app.tools.builtin.page_tools._doc_paths", return_value=["paper.pdf"]):
            out = execute_tool(
                "read_page",
                {"doc_id": "paper.pdf", "pages": [0, -2]},
                ctx,
            )
        self.assertIn("No valid pages", out)

    def test_output_is_bounded_with_continuation(self):
        ctx = _ctx(["paper.pdf"])
        big = "x" * 9000
        chunks = [
            {"text": big, "page": 3},
            {"text": big, "page": 4},
            {"text": big, "page": 5},
        ]
        with patch("app.tools.builtin.page_tools._doc_paths", return_value=["paper.pdf"]), \
             patch("app.tools.builtin.page_tools.page_chunks", return_value=chunks):
            out = execute_tool(
                "read_page",
                {"doc_id": "paper.pdf", "pages": [3, 4, 5]},
                ctx,
            )
        self.assertIn('"truncated": true', out)
        self.assertIn('"remaining_pages": [4, 5]', out)
        self.assertIn("read_page again", out)

    def test_rejects_more_than_ten_pages(self):
        ctx = _ctx(["paper.pdf"])
        out = execute_tool(
            "read_page",
            {"doc_id": "paper.pdf", "pages": list(range(1, 12))},
            ctx,
        )
        self.assertIn("Invalid arguments", out)

    def test_rejects_empty_pages_list(self):
        ctx = _ctx(["paper.pdf"])
        out = execute_tool(
            "read_page",
            {"doc_id": "paper.pdf", "pages": []},
            ctx,
        )
        self.assertIn("Invalid arguments", out)


class DescribeToolCallTest(unittest.TestCase):
    def test_read_page_single_page(self):
        from app.reasoning.answer_nodes import _describe_tool_call

        line = _describe_tool_call(
            "read_page", '{"doc_id": "a.pdf", "pages": [3]}'
        )
        self.assertEqual(line, "Reading page 3…")

    def test_read_page_multiple_pages(self):
        from app.reasoning.answer_nodes import _describe_tool_call

        line = _describe_tool_call(
            "read_page", '{"doc_id": "a.pdf", "pages": [50, 3]}'
        )
        self.assertEqual(line, "Reading pages 3, 50…")


class FormatContextPageTest(unittest.TestCase):
    def test_renders_page_line_when_present(self):
        from app.reasoning.formatting import format_context

        text = format_context([{"title": "paper.pdf", "url": "paper.pdf", "page": 7, "text": "body"}])
        self.assertIn("Page: 7\n", text)

    def test_omits_page_line_when_none(self):
        from app.reasoning.formatting import format_context

        text = format_context([{"title": "note.md", "url": "note.md", "page": None, "text": "body"}])
        self.assertNotIn("Page:", text)

    def test_read_page_no_pages(self):
        from app.reasoning.answer_nodes import _describe_tool_call

        line = _describe_tool_call("read_page", '{"doc_id": "a.pdf"}')
        self.assertEqual(line, "Reading pages…")


if __name__ == "__main__":
    unittest.main()
