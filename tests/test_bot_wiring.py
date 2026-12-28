"""
Checks that main.py is wired to the research module and rotates forecasting models.
No network needed.

Run from the repo root:
    uv run python -m unittest discover -s tests -v
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("METACULUS_TOKEN", "test-token")
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")

import main  # noqa: E402
from forecasting_tools import GeneralLlm  # noqa: E402


def make_bot():
    return main.SpringTemplateBot2027(
        research_reports_per_question=1,
        predictions_per_research_report=5,
        publish_reports_to_metaculus=False,
        llms={
            "default": GeneralLlm(
                model="anthropic/claude-sonnet-5-6", temperature=0.3, timeout=160, allowed_tries=2
            ),
            "summarizer": "anthropic/claude-haiku-5-5",
            "researcher": "claude-web-search",
            "parser": "anthropic/claude-haiku-5-5",
        },
    )


class WiringTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        main.SpringTemplateBot2027._forecaster_calls = 0

    def test_forecasters_rotate_across_models(self):
        bot = make_bot()
        used = [bot._next_forecaster().model for _ in range(5)]
        self.assertEqual(
            used,
            [
                "anthropic/claude-sonnet-5-6",
                "anthropic/claude-opus-5-6",
                "anthropic/claude-sonnet-5-6",
                "anthropic/claude-opus-5-6",
                "anthropic/claude-sonnet-5-6",
            ],
        )

    def test_rotated_forecaster_keeps_default_settings(self):
        bot = make_bot()
        llm = bot._next_forecaster()
        self.assertEqual(llm.litellm_kwargs["temperature"], 0.3)
        self.assertEqual(llm.litellm_kwargs["timeout"], 160)

    async def test_run_research_uses_claude_web_search(self):
        bot = make_bot()
        question = mock.Mock()
        question.question_text = "Will X happen?"
        question.resolution_criteria = "Resolves yes if X."
        question.fine_print = "None."
        question.background_info = "Some background."
        question.page_url = "https://example.test/q/1"
        with mock.patch.object(
            main, "research_question", new=mock.AsyncMock(return_value="REPORT")
        ) as fake:
            result = await bot.run_research(question)
        self.assertEqual(result, "REPORT")
        fake.assert_awaited_once_with(
            "Will X happen?", "Resolves yes if X.", "None.", "Some background."
        )


if __name__ == "__main__":
    unittest.main()
