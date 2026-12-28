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
                model="anthropic/claude-sonnet-5-6", timeout=160, allowed_tries=2
            ),
            "summarizer": "anthropic/claude-haiku-5-5",
            "researcher": "claude-web-search",
            "parser": "anthropic/claude-haiku-5-5",
        },
    )


def fake_question(question_id):
    question = mock.Mock()
    question.id_of_question = question_id
    question.page_url = f"https://example.test/q/{question_id}"
    return question


class WiringTests(unittest.IsolatedAsyncioTestCase):
    def test_forecasters_rotate_across_models(self):
        bot = make_bot()
        question = fake_question(1)
        used = [bot._next_forecaster(question).model for _ in range(5)]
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

    def test_rotation_is_per_question_when_questions_interleave(self):
        bot = make_bot()
        first, second = fake_question(1), fake_question(2)
        used = {1: [], 2: []}
        # Three questions at a time means calls for different questions mix together.
        for question in (first, second, second, first, first, second, first, second, second, first):
            used[question.id_of_question].append(bot._next_forecaster(question).model)
        expected = [
            "anthropic/claude-sonnet-5-6",
            "anthropic/claude-opus-5-6",
            "anthropic/claude-sonnet-5-6",
            "anthropic/claude-opus-5-6",
            "anthropic/claude-sonnet-5-6",
        ]
        self.assertEqual(used[1], expected)
        self.assertEqual(used[2], expected)

    def test_three_questions_at_a_time(self):
        self.assertEqual(main.SpringTemplateBot2027._max_concurrent_questions, 3)
        self.assertEqual(main.SpringTemplateBot2027._concurrency_limiter._value, 3)

    def test_timing_note_gives_open_close_and_resolve_dates(self):
        from datetime import datetime, timezone

        question = fake_question(1)
        question.open_time = datetime(2027, 1, 25, 6, 0, tzinfo=timezone.utc)
        question.close_time = datetime(2027, 1, 25, 9, 0, tzinfo=timezone.utc)
        question.scheduled_resolution_time = datetime(2027, 3, 1, tzinfo=timezone.utc)
        note = main.SpringTemplateBot2027._timing_note(question)
        self.assertIn("opened for forecasts on 2027-01-25 06:00 UTC", note)
        self.assertIn("closes to new forecasts on 2027-01-25 09:00 UTC", note)
        self.assertIn("scheduled to resolve on 2027-03-01 00:00 UTC", note)
        # No dates known: no line at all, so the prompt has no stray text.
        self.assertEqual(main.SpringTemplateBot2027._timing_note(fake_question(2)), "")

    def test_numeric_prompt_asks_for_tail_percentiles(self):
        import inspect

        for method in ("_run_forecast_on_numeric", "_run_forecast_on_date"):
            source = inspect.getsource(getattr(main.SpringTemplateBot2027, method))
            for percentile in (1, 5, 10, 20, 40, 60, 80, 90, 95, 99):
                self.assertIn(f"Percentile {percentile}:", source)

    def test_rotated_forecaster_keeps_default_settings(self):
        bot = make_bot()
        llm = bot._next_forecaster(fake_question(1))
        self.assertIsNone(llm.litellm_kwargs.get("temperature"))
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
            "Will X happen?",
            "Resolves yes if X.",
            "None.",
            "Some background.",
            details="Question page: https://example.test/q/1",
        )


if __name__ == "__main__":
    unittest.main()
