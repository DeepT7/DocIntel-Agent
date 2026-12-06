"""Tests for the ``search_text`` literal keyword tool (all Qdrant mocked)."""

import unittest
from unittest.mock import patch

from app.core.scope import normalize_root
from app.tools.base import ToolContext

SCOPE = normalize_root("data/docs")


class FakePoint:
    def __init__(self, payload):
        self.payload = payload


def _point(chunk_id, path, text, section_id="s0", title="Overview", chunk_type="text"):
    return FakePoint(
        {
            "chunk_id": chunk_id,
            "path": path,
            "section_id": section_id,
            "section_title_clean": title,
            "chunk_type": chunk_type,
            "text": text,
        }
    )


class SearchTextToolTest(unittest.TestCase):
    def _run(self, query, points, *, page_size=1, doc=None):
        from app.tools.builtin import keyword_tools

        ctx = ToolContext(index_dir=None, scope_dir=SCOPE, extra={})
        args = keyword_tools.SearchTextArgs(query=query, doc=doc)
        calls = {"n": 0}

        def fake_scroll(**kwargs):
            offset = kwargs.get("offset") or 0
            page = points[offset : offset + page_size]
            nxt = offset + page_size if offset + page_size < len(points) else None
            calls["n"] += 1
            calls["last"] = kwargs
            return page, nxt

        with patch.object(keyword_tools, "get_client") as client:
            client.return_value.scroll.side_effect = fake_scroll
            result = keyword_tools.search_text_handler(args, ctx)
        return result, calls.get("last")

    def test_exact_citation_marker_is_not_tokenised(self):
        points = [
            _point("f:1", "p.pdf", "The method is CoG [29] in Table I."),
            _point("f:2", "p.pdf", "Only 29% of users agree."),
            _point("f:3", "p.pdf", "Published in 2029 by someone."),
        ]
        result, _ = self._run("[29]", points)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["matches"][0]["chunk_id"], "f:1")
        self.assertIn("[29]", result["matches"][0]["snippet"])

    def test_case_insensitive_match(self):
        points = [_point("f:1", "p.pdf", "Reference: Copy is all you need")]
        result, _ = self._run("copy is ALL you need", points)
        self.assertEqual(result["count"], 1)

    def test_vectors_off_and_payload_is_projected(self):
        points = [_point("f:1", "p.pdf", "mentions ALG-3 here")]
        result, last = self._run("ALG-3", points)
        self.assertEqual(result["count"], 1)
        self.assertFalse(last.get("with_vectors"))
        self.assertIn("text", last.get("with_payload") or [])
        self.assertNotIn("row_count", last.get("with_payload") or [])

    def test_dedupes_same_chunk_id(self):
        points = [
            _point("f:1", "p.pdf", "CoG appears here"),
            _point("f:1", "p.pdf", "CoG appears here again"),
        ]
        result, _ = self._run("CoG", points)
        self.assertEqual(result["count"], 1)

    def test_truncated_flag_when_hits_remain(self):
        points = [_point(f"f:{i}", "p.pdf", "omega repeated") for i in range(20)]
        result, _ = self._run("omega", points, page_size=2)
        self.assertEqual(result["count"], 8)  # default KEYWORD_SEARCH_LIMIT
        self.assertTrue(result["truncated"])

    def test_scope_root_filter_is_applied(self):
        points = [_point("f:1", "p.pdf", "CoG [29]")]
        _, last = self._run("CoG", points)
        keys = [c.key for c in last["scroll_filter"].must]
        self.assertIn("root", keys)

    def test_stop_word_phrase_matches(self):
        points = [
            _point("f:1", "p.pdf", "the point is all you need to know"),
            _point("f:2", "p.pdf", "unrelated sentence"),
        ]
        result, _ = self._run("is all you need", points)
        ids = [m["chunk_id"] for m in result["matches"]]
        self.assertEqual(ids, ["f:1"])

    def test_single_stop_word_is_searchable(self):
        points = [
            _point("f:1", "p.pdf", "value of the metric"),
            _point("f:2", "p.pdf", "unrelated sentence"),
        ]
        result, _ = self._run("of", points)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["matches"][0]["chunk_id"], "f:1")

    def test_empty_query_errors(self):
        result, _ = self._run("   ", [])
        self.assertIn("error", result)


if __name__ == "__main__":
    unittest.main()
