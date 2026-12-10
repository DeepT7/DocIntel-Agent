"""Tests for the tool registry schema and the bounded tool loop in ``answer_node``."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from app.ingestion.raw_assets import table_id_for
from app.tools import ToolContext
from app.tools.registry import execute_tool, get_openai_tools

FILE_ID = "e" * 32


def _raw_table(table_id: str, rows: list[list[str]]) -> dict:
    return {
        "table_id": table_id,
        "file_id": FILE_ID,
        "path": "doc.md",
        "section_id": "s1",
        "breadcrumb": "Results",
        "caption": "Table 1: Costs",
        "table_number": "1",
        "headers": rows[0] if rows else [],
        "rows": rows,
        "row_count": max(len(rows) - 1, 0),
        "col_count": len(rows[0]) if rows else 0,
    }


def _table_chunk(table_id: str) -> dict:
    return {
        "chunk_id": "chunk:1",
        "chunk_type": "table_stub",
        "asset_id": table_id,
        "text": (
            "[Document: doc.md | Section: Results]\n\n"
            "[TABLE STUB | ID: " + table_id + "]\n"
            "Caption: Table 1: Costs\n"
            "Columns: Item, Cost\n"
            "Row Entities: alpha, beta\n"
            "Total Rows: 2"
        ),
        "title": "doc",
        "url": "doc.md",
        "section_id": "s1",
        "section_titles": ["Results"],
        "section_heading": "Results",
        "caption": "Table 1: Costs",
        "table_number": "1",
        "headers": ["Item", "Cost"],
        "row_count": 2,
    }


class ToolSchemaTest(unittest.TestCase):
    def test_read_raw_table_schema_is_openai_shaped(self):
        tools = get_openai_tools()
        names = [tool["function"]["name"] for tool in tools]
        self.assertIn("read_raw_table", names)

        spec = next(t for t in tools if t["function"]["name"] == "read_raw_table")
        self.assertEqual(spec["type"], "function")
        function = spec["function"]
        self.assertTrue(function["description"])

        params = function["parameters"]
        self.assertEqual(params["type"], "object")
        self.assertIn("asset_id", params["properties"])
        self.assertIn("asset_id", params["required"])
        self.assertEqual(params["properties"]["asset_id"]["type"], "string")
        # Optional tuning arguments must not be required.
        self.assertNotIn("row_keyword", params["required"])
        self.assertNotIn("limit", params["required"])

        # Schema must survive JSON round-trip (providers serialize it).
        json.loads(json.dumps(spec))

    def test_disabled_tools_are_not_advertised(self):
        names = [tool["function"]["name"] for tool in get_openai_tools()]
        self.assertNotIn("view_image", names)

    def test_inspect_image_schema_is_advertised(self):
        tools = get_openai_tools()
        names = [tool["function"]["name"] for tool in tools]
        self.assertIn("inspect_image", names)

        spec = next(t for t in tools if t["function"]["name"] == "inspect_image")
        function = spec["function"]
        self.assertTrue(function["description"])
        params = function["parameters"]
        self.assertEqual(params["type"], "object")
        self.assertIn("asset_id", params["properties"])
        self.assertIn("asset_id", params["required"])
        # ``question`` is optional focus, never required.
        self.assertNotIn("question", params["required"])
        json.loads(json.dumps(spec))


class ExecuteToolTest(unittest.TestCase):
    def test_execute_tool_returns_table_rows(self):
        table_id = table_id_for(FILE_ID, "s1", 0)
        raw = _raw_table(table_id, [["Item", "Cost"], ["alpha", "1"]])
        ctx = ToolContext(index_dir=Path("."))
        with patch(
            "app.tools.builtin.table_tools.read_raw_table", return_value=raw
        ):
            output = execute_tool(
                "read_raw_table", json.dumps({"asset_id": table_id}), ctx
            )
        self.assertIn("alpha", output)
        self.assertIn("1", output)

    def test_execute_tool_reports_unknown_tool(self):
        output = execute_tool("no_such_tool", "{}", ToolContext(index_dir=Path(".")))
        self.assertIn("error", output)

    def test_execute_tool_reports_bad_json(self):
        output = execute_tool(
            "read_raw_table", "{not json", ToolContext(index_dir=Path("."))
        )
        self.assertIn("error", output)


class AnswerNodeToolLoopTest(unittest.TestCase):
    def _run(self, tool_responses, chunk, **kwargs):
        from app.reasoning.answer_nodes import answer_node

        captured = {"contexts": []}

        def fake_generate_answer(query, context, thinking=False, available_documents=None):
            captured["contexts"].append(context)
            return "fallback answer"

        with patch(
            "app.reasoning.answer_nodes._generate_with_tools",
            side_effect=tool_responses,
        ) as mocked, patch(
            "app.reasoning.answer_nodes.generate_answer",
            side_effect=fake_generate_answer,
        ):
            result = answer_node(
                {"query": "What is the cost of alpha in Table 1?", "retrieved_chunks": [chunk]}
            )
        return result, captured, mocked

    def test_zero_tool_call_path_answers_in_one_round(self):
        table_id = table_id_for(FILE_ID, "s1", 0)
        raw = _raw_table(table_id, [["Item", "Cost"], ["alpha", "1"]])
        responses = [{"ok": True, "content": "alpha costs 1.", "tool_calls": []}]

        with patch(
            "app.tools.builtin.table_tools.read_raw_table", return_value=raw
        ):
            result, captured, mocked = self._run(responses, _table_chunk(table_id))

        self.assertEqual(result["answer"], "alpha costs 1.")
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(captured["contexts"], [])
        # Auto-hydration already inlined the rows for a small table.
        self.assertIn("| alpha | 1 |", result["context"])

    def test_tool_call_path_invokes_read_raw_table_then_answers(self):
        table_id = table_id_for(FILE_ID, "s1", 0)
        raw = _raw_table(table_id, [["Item", "Cost"], ["alpha", "1"]])
        responses = [
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_raw_table",
                            "arguments": json.dumps({"asset_id": table_id}),
                        },
                    }
                ],
            },
            {"ok": True, "content": "alpha costs 1.", "tool_calls": []},
        ]

        with patch(
            "app.tools.builtin.table_tools.read_raw_table", return_value=raw
        ):
            result, captured, mocked = self._run(responses, _table_chunk(table_id))

        self.assertEqual(result["answer"], "alpha costs 1.")
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(captured["contexts"], [])
        # The second call must carry the tool result in the message list.
        second_messages = mocked.call_args_list[1].args[0]
        roles = [m["role"] for m in second_messages]
        self.assertIn("tool", roles)
        tool_message = next(m for m in second_messages if m["role"] == "tool")
        self.assertEqual(tool_message["tool_call_id"], "call_1")
        self.assertIn("alpha", tool_message["content"])

    def test_provider_without_tool_support_falls_back_to_plain_generation(self):
        table_id = table_id_for(FILE_ID, "s1", 0)
        raw = _raw_table(table_id, [["Item", "Cost"], ["alpha", "1"]])
        responses = [
            {"ok": False, "content": "", "tool_calls": [], "error": "400 tools unsupported"}
        ]

        with patch(
            "app.tools.builtin.table_tools.read_raw_table", return_value=raw
        ):
            result, captured, mocked = self._run(responses, _table_chunk(table_id))

        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(len(captured["contexts"]), 1)
        self.assertEqual(result["answer"], "fallback answer")
        # Auto-hydration still produced the inline rows for the fallback prompt.
        self.assertIn("| alpha | 1 |", captured["contexts"][0])


    def test_text_tool_call_in_content_is_not_an_answer(self):
        table_id = table_id_for(FILE_ID, "s1", 0)
        raw = _raw_table(table_id, [["Item", "Cost"], ["alpha", "1"]])
        text_call = (
            "<tool_call>read_raw_table<arg_key>asset_id</arg_key>"
            f"<arg_value>{table_id}</arg_value></tool_call>"
        )
        responses = [{"ok": True, "content": text_call, "tool_calls": []}]

        with patch(
            "app.tools.builtin.table_tools.read_raw_table", return_value=raw
        ):
            result, captured, mocked = self._run(responses, _table_chunk(table_id))

        self.assertEqual(mocked.call_count, 1)
        self.assertNotIn("<tool_call>", result["answer"])
        self.assertEqual(result["answer"], "fallback answer")
        self.assertEqual(len(captured["contexts"]), 1)

    def test_loop_exhausted_forces_final_answer(self):
        from app.core.config import TOOL_LOOP_MAX_ROUNDS

        table_id = table_id_for(FILE_ID, "s1", 0)
        raw = _raw_table(table_id, [["Item", "Cost"], ["alpha", "1"]])
        endless_call = {
            "ok": True,
            "content": "",
            "tool_calls": [
                {
                    "id": "call_x",
                    "type": "function",
                    "function": {
                        "name": "read_raw_table",
                        "arguments": json.dumps({"asset_id": table_id}),
                    },
                }
            ],
        }
        # Every round returns another tool call; the loop must stop at the cap
        # and ask for a final answer with tool_choice="none".
        responses = [endless_call] * TOOL_LOOP_MAX_ROUNDS + [
            {"ok": True, "content": "forced answer", "tool_calls": []}
        ]

        with patch(
            "app.tools.builtin.table_tools.read_raw_table", return_value=raw
        ):
            result, captured, mocked = self._run(responses, _table_chunk(table_id))

        self.assertEqual(result["answer"], "forced answer")
        self.assertEqual(mocked.call_count, TOOL_LOOP_MAX_ROUNDS + 1)
        # The extra call is the forced one: it must forbid further tool calls.
        self.assertEqual(mocked.call_args_list[-1].kwargs.get("tool_choice"), "none")
        self.assertEqual(captured["contexts"], [])


class AnswerNodeWebFallbackTest(unittest.TestCase):
    SEARCH_RESULT = {
        "ok": True,
        "error": "",
        "results": [
            {
                "title": "Alpha costs",
                "url": "https://example.com/alpha",
                "content": "Alpha costs 1 euro.",
            }
        ],
    }

    def _run(self, state, responses=None):
        from app.reasoning.answer_nodes import answer_node

        responses = responses or [
            {"ok": True, "content": "alpha costs 1 euro.", "tool_calls": []}
        ]

        def fake_generate_answer(query, context, thinking=False, available_documents=None):
            return "fallback answer"

        with patch(
            "app.reasoning.answer_nodes.tavily_search", return_value=self.SEARCH_RESULT
        ) as search, patch(
            "app.reasoning.answer_nodes._generate_with_tools",
            side_effect=responses,
        ) as mocked, patch(
            "app.reasoning.answer_nodes.generate_answer",
            side_effect=fake_generate_answer,
        ):
            result = answer_node(state)
        return result, search, mocked

    def test_empty_retrieval_searches_web_proactively(self):
        result, search, mocked = self._run(
            {"query": "alpha cost", "retrieved_chunks": [], "allow_external": True}
        )

        search.assert_called_once_with("alpha cost")
        self.assertEqual(len(result["external_sources"]), 1)
        self.assertEqual(
            result["external_sources"][0],
            {
                "title": "Alpha costs",
                "url": "https://example.com/alpha",
                "snippet": "Alpha costs 1 euro.",
            },
        )
        self.assertIn("Alpha costs 1 euro.", result["context"])
        self.assertEqual(result["answer"], "alpha costs 1 euro.")
        # The proactive search seeds the context, but the model may still call
        # web_search for a follow-up query in the same turn.
        advertised = [t["function"]["name"] for t in mocked.call_args_list[0].args[1]]
        self.assertIn("web_search", advertised)

    def test_no_search_when_external_disabled(self):
        result, search, mocked = self._run(
            {"query": "alpha cost", "retrieved_chunks": [], "allow_external": False}
        )

        search.assert_not_called()
        self.assertEqual(result["external_sources"], [])
        self.assertEqual(result["answer"], "alpha costs 1 euro.")
        advertised = [t["function"]["name"] for t in mocked.call_args_list[0].args[1]]
        self.assertNotIn("web_search", advertised)

    def test_no_search_when_chunks_retrieved(self):
        result, search, mocked = self._run(
            {
                "query": "alpha cost",
                "retrieved_chunks": [{"chunk_id": "c1", "text": "local text"}],
                "allow_external": True,
            }
        )

        search.assert_not_called()
        self.assertEqual(result["external_sources"], [])
        # With chunks present, web_search stays available to the LLM.
        advertised = [t["function"]["name"] for t in mocked.call_args_list[0].args[1]]
        self.assertIn("web_search", advertised)

    def test_llm_web_search_call_populates_external_sources(self):
        from app.reasoning import answer_nodes

        responses = [
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_web",
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "arguments": json.dumps({"query": "alpha cost"}),
                        },
                    }
                ],
            },
            {"ok": True, "content": "alpha costs 1 euro.", "tool_calls": []},
        ]
        captured = {}

        with patch(
            "app.reasoning.answer_nodes._generate_with_tools",
            side_effect=responses,
        ) as mocked, patch(
            "app.tools.builtin.search_tools.tavily_search",
            return_value=self.SEARCH_RESULT,
        ) as search:
            result = answer_nodes.answer_node(
                {
                    "query": "alpha cost",
                    "retrieved_chunks": [{"chunk_id": "c1", "text": "local text"}],
                    "allow_external": True,
                }
            )
            captured["mocked"] = mocked

        search.assert_called_once_with("alpha cost", 5)
        self.assertEqual(
            result["external_sources"],
            [
                {
                    "title": "Alpha costs",
                    "url": "https://example.com/alpha",
                    "snippet": "Alpha costs 1 euro.",
                }
            ],
        )
        # The LLM receives the JSON tool output produced by the real web_search handler.
        second_messages = mocked.call_args_list[1].args[0]
        tool_message = next(m for m in second_messages if m["role"] == "tool")
        parsed_tool_output = json.loads(tool_message["content"])
        self.assertTrue(parsed_tool_output["ok"])
        self.assertEqual(parsed_tool_output["results"][0]["title"], "Alpha costs")
        self.assertEqual(result["answer"], "alpha costs 1 euro.")

    def test_llm_web_search_failure_keeps_external_sources_empty(self):
        from app.reasoning import answer_nodes

        responses = [
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_web",
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "arguments": json.dumps({"query": "alpha cost"}),
                        },
                    }
                ],
            },
            {"ok": True, "content": "could not verify online.", "tool_calls": []},
        ]
        failed = {"ok": False, "results": [], "error": "Web search failed: timeout"}

        with patch(
            "app.reasoning.answer_nodes._generate_with_tools",
            side_effect=responses,
        ) as mocked, patch(
            "app.tools.builtin.search_tools.tavily_search",
            return_value=failed,
        ):
            result = answer_nodes.answer_node(
                {
                    "query": "alpha cost",
                    "retrieved_chunks": [{"chunk_id": "c1", "text": "local text"}],
                    "allow_external": True,
                }
            )

        self.assertEqual(result["external_sources"], [])
        second_messages = mocked.call_args_list[1].args[0]
        tool_message = next(m for m in second_messages if m["role"] == "tool")
        parsed = json.loads(tool_message["content"])
        self.assertFalse(parsed["ok"])
        self.assertIn("timeout", parsed["error"])

    def test_web_search_oversized_results_remain_valid_json(self):
        from app.reasoning.answer_nodes import _web_refs_from_tool_output

        huge_results = {
            "ok": True,
            "error": "",
            "results": [
                {
                    "title": f"Result {i}",
                    "url": f"https://example.com/{i}",
                    "content": "word " * 2000,
                }
                for i in range(5)
            ],
        }
        with patch(
            "app.tools.builtin.search_tools.tavily_search",
            return_value=huge_results,
        ):
            output = execute_tool(
                "web_search",
                {"query": "alpha cost", "max_results": 5},
                ToolContext(index_dir=Path(".")),
            )

        parsed = json.loads(output)
        self.assertTrue(parsed["ok"])
        refs = _web_refs_from_tool_output(output)
        self.assertEqual(len(refs), 5)
        self.assertEqual(refs[0]["url"], "https://example.com/0")

    def test_failed_search_degrades_to_empty_context(self):
        with patch(
            "app.reasoning.answer_nodes.tavily_search",
            return_value={"ok": False, "results": [], "error": "no key"},
        ):
            from app.reasoning.answer_nodes import answer_node

            with patch(
                "app.reasoning.answer_nodes._generate_with_tools",
                return_value={"ok": True, "content": "no answer", "tool_calls": []},
            ):
                result = answer_node(
                    {"query": "alpha cost", "retrieved_chunks": [], "allow_external": True}
                )

        self.assertEqual(result["external_sources"], [])
        self.assertEqual(result["answer"], "no answer")

    def test_duplicate_web_calls_dedup_by_url(self):
        from app.reasoning import answer_nodes

        responses = [
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "arguments": json.dumps({"query": "alpha cost"}),
                        },
                    }
                    for i in range(2)
                ],
            },
            {"ok": True, "content": "done", "tool_calls": []},
        ]
        with patch(
            "app.reasoning.answer_nodes._generate_with_tools",
            side_effect=responses,
        ), patch(
            "app.tools.builtin.search_tools.tavily_search",
            return_value=self.SEARCH_RESULT,
        ):
            result = answer_nodes.answer_node(
                {
                    "query": "alpha cost",
                    "retrieved_chunks": [{"chunk_id": "c1", "text": "local text"}],
                    "allow_external": True,
                }
            )

        self.assertEqual(len(result["external_sources"]), 1)


if __name__ == "__main__":
    unittest.main()


class TextToolCallDetectionTest(unittest.TestCase):
    def test_detects_prompt_template_calls(self):
        from app.reasoning.generation import _text_tool_call

        self.assertTrue(
            _text_tool_call(
                "<tool_call>inspect_image<arg_key>asset_id</arg_key>"
                "<arg_value>x_s0_p3</arg_value></tool_call>"
            )
        )
        self.assertTrue(_text_tool_call('```json\n{"tool": "inspect_image"}\n```'))

    def test_plain_answers_are_not_flagged(self):
        from app.reasoning.generation import _text_tool_call

        self.assertFalse(_text_tool_call("The old gate appears in 1 figure."))
        self.assertFalse(_text_tool_call('{"answer": 1}'))
        self.assertFalse(_text_tool_call('{"name": "list_images"}'))
        self.assertFalse(_text_tool_call(""))


class TextToolCallDetectionMoreTest(unittest.TestCase):
    def test_nested_invoke_and_prose_prefix_are_flagged(self):
        from app.reasoning.generation import _text_tool_call

        self.assertTrue(
            _text_tool_call(
                'I will read the image.<tool_call>inspect_image<arg_key>path'
                "</arg_key><arg_value>x.pdf</arg_value></tool_call>"
            )
        )
        self.assertTrue(_text_tool_call("<tool_use><name>list_images</name></tool_use>"))
