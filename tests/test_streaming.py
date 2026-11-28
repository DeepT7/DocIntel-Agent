"""Tests for the SSE progress events emitted while the answer turn runs."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from app.reasoning import streaming
from app.reasoning.answer_nodes import _describe_tool_call, answer_node

FILE_ID = "f" * 32
TABLE_ID = f"{FILE_ID}_s1_t0"


def _tool_call(name: str, args: dict, call_id: str = "call_1") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _messages(events: list[dict]) -> list[str]:
    return [e["message"] for e in events if e.get("type") == "status"]


class DescribeToolCallTest(unittest.TestCase):
    def test_table_tool_names_the_table(self):
        text = _describe_tool_call("read_raw_table", json.dumps({"asset_id": TABLE_ID}))
        self.assertIn("Reading table", text)
        self.assertIn(TABLE_ID, text)

    def test_insight_tool_names_the_document(self):
        text = _describe_tool_call(
            "get_document_insight", json.dumps({"path": "papers/foo.pdf"})
        )
        self.assertIn("Summarizing insight for document", text)
        self.assertIn("foo.pdf", text)

    def test_web_search_names_the_query(self):
        text = _describe_tool_call("web_search", json.dumps({"query": "alpha cost"}))
        self.assertIn("web", text.lower())
        self.assertIn("alpha cost", text)

    def test_malformed_arguments_still_produce_a_line(self):
        text = _describe_tool_call("read_raw_table", "{not json")
        self.assertTrue(text)
        self.assertNotIn("{not json", text)

    def test_unknown_tool_gets_a_generic_line(self):
        self.assertTrue(_describe_tool_call("no_such_tool", "{}"))


class AnswerNodeStatusEventsTest(unittest.TestCase):
    def _run(self, responses, emit):
        with patch(
            "app.reasoning.answer_nodes._generate_with_tools", side_effect=responses
        ), patch(
            "app.reasoning.answer_nodes.execute_tool", return_value="tool output"
        ), patch(
            "app.reasoning.answer_nodes.generate_answer", return_value="fallback"
        ), patch(
            "app.reasoning.answer_nodes._available_documents", return_value=[]
        ):
            token = streaming.install_emitter(emit)
            try:
                return answer_node(
                    {
                        "query": "alpha cost",
                        "retrieved_chunks": [{"chunk_id": "c1", "text": "local text"}],
                    }
                )
            finally:
                streaming.reset_emitter(token)

    def test_tool_round_publishes_progress_then_answer(self):
        recorder = streaming.RecordingEmitter()
        result = self._run(
            [
                {
                    "ok": True,
                    "content": "",
                    "tool_calls": [_tool_call("read_raw_table", {"asset_id": TABLE_ID})],
                },
                {"ok": True, "content": "alpha costs 1.", "tool_calls": []},
            ],
            recorder,
        )

        self.assertEqual(result["answer"], "alpha costs 1.")
        messages = _messages(recorder.events)
        self.assertIn(f"Reading table {TABLE_ID}…", messages)
        self.assertIn("Composing the answer…", messages)
        # The tool status must come before the answer is assembled.
        self.assertLess(
            messages.index(f"Reading table {TABLE_ID}…"),
            messages.index("Composing the answer…"),
        )

    def test_zero_tool_path_still_reports_assembly(self):
        recorder = streaming.RecordingEmitter()
        self._run(
            [{"ok": True, "content": "alpha costs 1.", "tool_calls": []}],
            recorder,
        )
        self.assertIn("Preparing context from the documents…", _messages(recorder.events))

    def test_no_emitter_is_a_no_op(self):
        # Without an installed emitter the node must not raise or change output.
        with patch(
            "app.reasoning.answer_nodes._generate_with_tools",
            return_value={"ok": True, "content": "ok", "tool_calls": []},
        ), patch(
            "app.reasoning.answer_nodes._available_documents", return_value=[]
        ):
            result = answer_node({"query": "q", "retrieved_chunks": []})
        self.assertEqual(result["answer"], "ok")


class StreamPlumbingTest(unittest.TestCase):
    def test_frame_format_is_a_single_data_line(self):
        frame = streaming.sse_frame("status", {"message": "dòng 1\ndòng 2"})
        self.assertTrue(frame.startswith("event: status\ndata: "))
        self.assertTrue(frame.endswith("\n\n"))
        self.assertEqual(frame.count("data:"), 1)
        payload = json.loads(frame.split("data: ", 1)[1].strip())
        self.assertEqual(payload["message"], "dòng 1\ndòng 2")

    def test_stream_events_forwards_events_and_ends(self):
        def body(emit):
            emit("status", {"message": "one"})
            emit("done", {"answer": "two"})

        chunks = list(streaming.stream_events(body))
        self.assertEqual(
            chunks,
            [
                streaming.sse_frame("status", {"message": "one"}),
                streaming.sse_frame("done", {"answer": "two"}),
            ],
        )

    def test_stream_events_reports_exceptions_then_continues(self):
        def body(emit):
            raise RuntimeError("boom")

        chunks = list(streaming.stream_events(body))
        self.assertIn("event: error", chunks[0])
        self.assertIn("boom", chunks[0])
        # The stream must still terminate cleanly (no dangling connection).
        self.assertEqual(len(chunks), 1)
