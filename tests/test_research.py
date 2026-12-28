"""
Tests for research.py. No network and no API key needed: the Anthropic API is faked.

Run from the repo root:
    uv run python -m unittest discover -s tests -v
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import research  # noqa: E402


def api_response(text="", stop_reason="end_turn", searches=1, citations=None, extra=None):
    content = list(extra or [])
    if text:
        block = {"type": "text", "text": text}
        if citations:
            block["citations"] = [
                {"type": "web_search_result_location", "url": u} for u in citations
            ]
        content.append(block)
    return {
        "content": content,
        "stop_reason": stop_reason,
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 200,
            "server_tool_use": {"web_search_requests": searches},
        },
    }


def client_returning(responses, seen=None):
    """A fake API that returns the given (status, json_or_text, headers) in order."""
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        status, body, headers = queue.pop(0)
        if isinstance(body, dict):
            return httpx.Response(status, json=body, headers=headers or {})
        return httpx.Response(status, text=body, headers=headers or {})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class ResearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        research.LEDGER = research.UsageLedger()
        self.env = mock.patch.dict(
            os.environ, {"ANTHROPIC_API_KEY": "test-key"}, clear=False
        )
        self.env.start()
        for name in ("RESEARCH_BUDGET_USD", "RESEARCH_MODEL", "RESEARCH_MAX_SEARCHES"):
            os.environ.pop(name, None)
        # These tests cover plain search. SearchToolTests covers the newer tool.
        os.environ["RESEARCH_SEARCH_TOOL"] = research.BASIC_SEARCH_TOOL
        research._use_basic_search = False
        # Skip real waiting between retries.
        self.sleep = mock.patch("research.asyncio.sleep", new=mock.AsyncMock())
        self.sleep.start()

    def tearDown(self):
        self.sleep.stop()
        self.env.stop()

    async def test_report_has_both_views_and_sources(self):
        seen = []
        client = client_returning(
            [
                (200, api_response("History says 3 of 10.", citations=["https://a.example/x"]), None),
                (200, api_response("Latest value is 42.", citations=["https://b.example/y", "https://a.example/x"]), None),
            ],
            seen,
        )
        report = await research.research_question("Will X happen?", "Resolves yes if X.", client=client)
        self.assertIn("## Outside view", report)
        self.assertIn("History says 3 of 10.", report)
        self.assertIn("## Inside view", report)
        self.assertIn("Latest value is 42.", report)
        self.assertEqual(report.count("https://a.example/x"), 1, "sources are de-duplicated")
        self.assertIn("https://b.example/y", report)
        # The request asks for the web search tool and includes the question.
        self.assertEqual(seen[0]["tools"][0]["type"], research.BASIC_SEARCH_TOOL)
        self.assertEqual(seen[0]["tools"][0]["max_uses"], 4)
        self.assertIn("Will X happen?", seen[0]["messages"][0]["content"])
        self.assertIn("Resolves yes if X.", seen[0]["messages"][0]["content"])
        self.assertIn("OUTSIDE VIEW", seen[0]["messages"][0]["content"])
        self.assertIn("INSIDE VIEW", seen[1]["messages"][0]["content"])

    async def test_pause_turn_is_continued(self):
        seen = []
        paused_blocks = [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}}]
        client = client_returning(
            [
                (200, api_response("Part one. ", stop_reason="pause_turn", extra=paused_blocks), None),
                (200, api_response("Part two."), None),
            ],
            seen,
        )
        text, _, usage = await research.ask_with_search(
            "prompt", client=client, api_key="k", model="claude-sonnet-5-6", max_searches=2, max_tokens=500
        )
        self.assertEqual(text, "Part one. Part two.")
        self.assertEqual(len(seen), 2)
        # The paused assistant turn is sent back unchanged.
        self.assertEqual(seen[1]["messages"][1]["role"], "assistant")
        self.assertEqual(seen[1]["messages"][1]["content"][0]["id"], "srvtoolu_1")
        self.assertEqual(usage.searches, 2)
        self.assertEqual(usage.input_tokens, 2000)

    async def test_rate_limit_is_retried(self):
        client = client_returning(
            [
                (429, "slow down", {"retry-after": "1"}),
                (200, api_response("ok"), None),
            ]
        )
        text, _, _ = await research.ask_with_search(
            "prompt", client=client, api_key="k", model="claude-sonnet-5-6", max_searches=1, max_tokens=100
        )
        self.assertEqual(text, "ok")

    async def test_bad_request_is_not_retried_and_hints_at_web_search_setting(self):
        client = client_returning([(400, '{"error":{"message":"web_search is not enabled"}}', None)])
        with self.assertRaises(research.ResearchError) as ctx:
            await research.ask_with_search(
                "prompt", client=client, api_key="k", model="claude-sonnet-5-6", max_searches=1, max_tokens=100
            )
        self.assertIn("Claude Console", str(ctx.exception))

    async def test_one_view_failing_keeps_the_other(self):
        client = client_returning(
            [
                (400, "bad", None),
                (200, api_response("Current status found."), None),
            ]
        )
        report = await research.research_question("Q?", client=client)
        self.assertIn("(Research for this part failed.)", report)
        self.assertIn("Current status found.", report)

    async def test_total_failure_returns_note_and_never_raises(self):
        client = client_returning([(400, "bad", None), (400, "bad", None)])
        report = await research.research_question("Q?", client=client)
        self.assertEqual(report, research.NO_RESEARCH_NOTE)

    async def test_missing_key_returns_note(self):
        os.environ.pop("ANTHROPIC_API_KEY")
        report = await research.research_question("Q?")
        self.assertEqual(report, research.NO_RESEARCH_NOTE)

    async def test_budget_stops_research(self):
        os.environ["RESEARCH_BUDGET_USD"] = "0.01"
        research.LEDGER.cost_usd = 0.02
        client = client_returning([])  # any request would fail the test
        report = await research.research_question("Q?", client=client)
        self.assertEqual(report, research.NO_RESEARCH_NOTE)
        self.assertEqual(research.LEDGER.skipped_for_budget, 1)

    async def test_api_key_never_appears_in_errors(self):
        os.environ["ANTHROPIC_API_KEY"] = "sk-secret-value"
        client = client_returning([(400, "bad request", None), (400, "bad request", None)])
        with self.assertLogs("research", level="ERROR") as logs:
            await research.research_question("Q?", client=client)
        self.assertNotIn("sk-secret-value", "\n".join(logs.output))


class RequestTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        research.LEDGER = research.UsageLedger()
        self.env = mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}, clear=False)
        self.env.start()

    def tearDown(self):
        self.env.stop()

    async def test_requests_turn_on_caching_and_carry_the_question_details(self):
        seen = []
        client = client_returning(
            [(200, api_response("outside"), None), (200, api_response("inside"), None)],
            seen=seen,
        )
        await research.research_question(
            "Q?", details="This question closes to new forecasts on 2027-01-25.", client=client
        )
        self.assertEqual(len(seen), 2)
        for payload in seen:
            self.assertEqual(payload["cache_control"], {"type": "ephemeral"})
            prompt = payload["messages"][0]["content"]
            self.assertIn("Prefer primary and official sources", prompt)
            self.assertIn("closes to new forecasts on 2027-01-25", prompt)


class SearchToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        research.LEDGER = research.UsageLedger()
        research._use_basic_search = False
        self.env = mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}, clear=False)
        self.env.start()
        os.environ.pop("RESEARCH_SEARCH_TOOL", None)

    def tearDown(self):
        self.env.stop()
        research._use_basic_search = False

    async def test_filtering_search_tool_is_the_default_and_prompt_states_the_limit(self):
        seen = []
        client = client_returning(
            [(200, api_response("outside"), None), (200, api_response("inside"), None)],
            seen=seen,
        )
        await research.research_question("Q?", client=client)
        for payload in seen:
            tool = payload["tools"][0]
            self.assertEqual(tool["type"], "web_search_20260318")
            self.assertEqual(tool["max_uses"], 4)
            self.assertIn("at most 4 searches", payload["messages"][0]["content"])

    async def test_env_var_selects_plain_search(self):
        os.environ["RESEARCH_SEARCH_TOOL"] = "web_search_20250305"
        seen = []
        client = client_returning(
            [(200, api_response("outside"), None), (200, api_response("inside"), None)],
            seen=seen,
        )
        await research.research_question("Q?", client=client)
        self.assertEqual({p["tools"][0]["type"] for p in seen}, {"web_search_20250305"})

    async def test_falls_back_to_plain_search_when_the_new_tool_is_refused(self):
        seen = []
        client = client_returning(
            [
                (400, "tool type web_search_20260318 is not supported", None),
                (200, api_response("outside"), None),
                (200, api_response("inside"), None),
            ],
            seen=seen,
        )
        report = await research.research_question("Q?", client=client)
        self.assertIn("outside", report)
        self.assertIn("inside", report)
        self.assertEqual(
            [p["tools"][0]["type"] for p in seen],
            ["web_search_20260318", "web_search_20250305", "web_search_20250305"],
        )

    async def test_paused_turn_continues_in_the_same_container(self):
        paused = api_response("part one ", stop_reason="pause_turn")
        paused["container"] = {"id": "container_123"}
        seen = []
        client = client_returning(
            [(200, paused, None), (200, api_response("part two"), None)], seen=seen
        )
        text, _, _ = await research.ask_with_search(
            "p", client=client, api_key="k", model="claude-sonnet-5-6",
            max_searches=4, max_tokens=100,
        )
        self.assertEqual(text, "part one part two")
        self.assertNotIn("container", seen[0])
        self.assertEqual(seen[1]["container"], "container_123")

    def test_result_urls_stand_in_when_there_are_no_citations(self):
        content = [
            {"type": "web_search_tool_result", "content": [
                {"type": "web_search_result", "url": "https://a.example/1"},
                {"type": "web_search_result", "url": "https://b.example/2"},
            ]},
            {"type": "code_execution_tool_result", "content": {
                "type": "code_execution_tool_result_error", "error_code": "unavailable"}},
            {"type": "text", "text": "report"},
        ]
        with self.assertLogs("research", level="WARNING") as logs:
            text, cited, found = research._collect_text_and_sources(content)
        self.assertEqual((text, cited), ("report", []))
        self.assertEqual(found, ["https://a.example/1", "https://b.example/2"])
        self.assertIn("unavailable", logs.output[0])


class CostTests(unittest.TestCase):
    def test_cost_math(self):
        usage = research.Usage(input_tokens=1_000_000, output_tokens=100_000, searches=5)
        # Sonnet: $2 in + $1 out + $0.05 searches
        self.assertAlmostEqual(usage.cost_usd("claude-sonnet-5-6"), 3.05)
        # Unknown models are priced as the most expensive one.
        self.assertAlmostEqual(usage.cost_usd("mystery"), 8.0 + 4.0 + 0.05)

    def test_usage_from_api_counts_cached_tokens(self):
        usage = research.Usage.from_api(
            {
                "input_tokens": 10,
                "cache_read_input_tokens": 5,
                "cache_creation_input_tokens": 1,
                "output_tokens": 7,
                "server_tool_use": {"web_search_requests": 3},
            }
        )
        self.assertEqual((usage.input_tokens, usage.output_tokens, usage.searches), (10, 7, 3))
        self.assertEqual((usage.cache_read_tokens, usage.cache_write_tokens), (5, 1))
        self.assertEqual(usage.total_input_tokens, 16)
        self.assertEqual(research.Usage.from_api(None).input_tokens, 0)

    def test_cached_tokens_are_priced_at_cache_rates(self):
        usage = research.Usage(cache_write_tokens=1_000_000, cache_read_tokens=1_000_000)
        # Sonnet input is $2 per million: writes cost 1.25x, reads 0.05x.
        self.assertAlmostEqual(usage.cost_usd("claude-sonnet-5-6"), 2.50 + 0.10)
        # Unknown models: $8 input, reads at the highest listed rate (0.1x).
        self.assertAlmostEqual(usage.cost_usd("mystery"), 10.0 + 0.8)


if __name__ == "__main__":
    unittest.main()
