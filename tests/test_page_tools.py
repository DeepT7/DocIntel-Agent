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


if __name__ == "__main__":
    unittest.main()
