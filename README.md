# forecast-bot

An autonomous forecasting bot for the Metaculus FutureEval bot tournaments. It competes as `taddymason-bot`. It researches each question on the web, makes several forecasts with two Claude models, and posts the combined forecast with its reasoning. No human reviews the forecasts before they are posted.

## Status

Spring 2027 is the bot's first season. It has no scored track record yet. Results will be added here after the first MiniBench round resolves.

## How it works

1. **Schedule.** A GitHub Actions workflow starts the bot every 20 minutes (at 7, 27 and 47 minutes past the hour). Each run looks for open questions in the Spring 2027 FutureEval tournament and in MiniBench, and skips questions the bot has already forecast. It works on up to three questions at a time.
2. **Research.** For each question, Claude Sonnet 5.6 writes two short reports using Anthropic's web search tool, with up to four searches per report:
   - an outside view: the reference class, base rates and long-run trend
   - an inside view: the resolution criteria, the current status, recent developments, market prices and fine-print risks

   The reports are told to prefer primary and official sources, to give numbers and dates, and not to forecast. If research fails, the bot still forecasts and tells the forecasters that no research was available.
3. **Forecast.** Five forecasts are made from the same research, alternating between two models: three from Claude Sonnet 5.6 and two from Claude Opus 5.6. Claude Haiku 5.5 reads the answer out of each forecast. forecasting-tools then combines the five: the median for binary and numeric questions, and the average for each option of a multiple-choice question. Binary forecasts are kept between 1% and 99%.
4. **Post.** The combined forecast is submitted to Metaculus with a comment that contains a summary of the research and each forecaster's answer and reasoning.

## What differs from the Metaculus template

This repository is a fork of [Metaculus/metac-bot-template](https://github.com/Metaculus/metac-bot-template).

| Area | Template | This bot |
|---|---|---|
| Research | One report from whichever search provider is configured, or none | Two reports per question (outside view and inside view), written by Claude with web search. See `research.py` |
| Models | One model asked five times | Five forecasts alternating between Sonnet 5.6 and Opus 5.6, counted per question |
| Numeric and date answers | Six percentiles, 10 to 90 | Ten percentiles, 1 to 99, so the forecaster sets the tails itself |
| Question dates | Not in the prompts | Open, close and scheduled resolution times are given to the researcher and the forecasters |
| Cost control | Estimated model cost in the run summary | Research tokens, searches and dollars are also tallied per run, and research stops when a per-run budget is spent |
| Providers | OpenRouter, AskNews and others | Anthropic only. One API key covers research and forecasting |

## Cost

Measured on 13 questions in December 2026 (10 test questions and the first 3 tournament questions), the bot cost about $0.41 per question: about $0.26 for research and about $0.14 for forecasting. This is a small sample, and the figures are estimates from token counts and list prices, not billing data.

Each run ends with a line like this one, from the first tournament run:

```
Research usage this run: 3 reports, 6 API calls, 24 searches, 408,616 input tokens (273,925 read from cache), 20,677 output tokens, about $0.81
```

Research has a per-run budget, `RESEARCH_BUDGET_USD`, which defaults to $5. Before researching a question the bot checks the run's research spend so far. Once it has reached the budget, the remaining questions in that run are forecast without research, and the summary line says how many reports were skipped. The budget covers research only, not the forecasting calls, and it resets on every run.

## Configuration

Two repository secrets are required (Settings, Secrets and variables, Actions):

| Secret | Purpose |
|---|---|
| `METACULUS_TOKEN` | Reads questions and posts forecasts as the bot account |
| `ANTHROPIC_API_KEY` | Pays for research and forecasting |

Web search must be enabled for the Anthropic organization in the Claude Console. If it is off, research requests fail with a 400 error and the bot forecasts without research.

Optional repository variables:

| Variable | Default | Purpose |
|---|---|---|
| `RESEARCH_MODEL` | `claude-sonnet-5-6` | Model that writes the research reports |
| `RESEARCH_SEARCH_TOOL` | `web_search_20260318` | Web search tool version. Set `web_search_20250305` for plain search without result filtering. If the API refuses the default, the bot falls back to plain search for the rest of the run |
| `REVIEW_BOT_ENABLED` | unset | Set to `true` to let the weekly review workflow run |

`research.py` also reads three settings that the workflows do not pass through. They keep their defaults in GitHub Actions unless you add them to the workflow files, and they can be set in `.env` for local runs:

| Setting | Default | Purpose |
|---|---|---|
| `RESEARCH_MAX_SEARCHES` | 4 | Web searches allowed per report |
| `RESEARCH_MAX_TOKENS` | 8000 | Output cap per research call, thinking included |
| `RESEARCH_BUDGET_USD` | 5 | Research spend allowed per run |

The forecasting models are set in `main.py`, in `_forecaster_models` and in the `llms` block near the bottom. The workflows also pass through other provider keys inherited from the template (OpenRouter, AskNews, Perplexity, Exa, OpenAI, Keenable). This bot does not use them.

## Workflows

| Workflow | What it does | Trigger in this repository |
|---|---|---|
| `run_bot_on_tournament.yaml` | Forecasts new questions in the Spring 2027 tournament and MiniBench | Scheduled every 20 minutes, and manual |
| `test_bot.yaml` | Forecasts the questions in the Metaculus bot testing area, to check a change end to end | Manual only |
| `run_bot_on_metaculus_cup.yaml` | Re-forecasts every question in the Metaculus Cup every two days | Disabled |
| `review_bot.yaml` | Scores the bot's resolved forecasts. Makes no forecasts and no model calls | Disabled. Its weekly schedule also needs `REVIEW_BOT_ENABLED` set to `true` |

The seasonal tournament ID is set by hand in `main.py` (`client.FE_SPRING_2027_ID`), because forecasting-tools 0.3.8 still points its "current" tournament at Fall 2026. It has to be changed at the start of each season. The Metaculus Cup mode still uses the library's own constant.

## Running your own copy

1. Fork this repository.
2. Create a Metaculus bot account and token at https://www.metaculus.com/futureeval/participate/ and add `METACULUS_TOKEN` and `ANTHROPIC_API_KEY` as repository secrets.
3. Enable Actions on the fork. In the Actions tab, disable any scheduled workflow you do not want. The tournament workflow spends money every time it finds new questions.
4. Run the Test Bot workflow by hand and read the log. Check the "Research usage this run" line and that every question shows no errors.
5. Fill in the tournament participation form linked from the page above. Metaculus asks for it each season.

To run locally, install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync --locked
cp .env.template .env        # then set METACULUS_TOKEN and ANTHROPIC_API_KEY in .env
uv run python main.py --mode test_questions
```

`--mode` accepts `tournament` (the default), `metaculus_cup` and `test_questions`. Local runs post real forecasts to Metaculus, the same as the workflows do.

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

The 25 tests use a fake API. They make no network calls, need no keys and cost nothing. They cover the research requests, retries, fallback and cost arithmetic, and the model rotation and prompt wiring in `main.py`. They do not check forecast quality.

## Files

| Path | Contents |
|---|---|
| `main.py` | The bot: prompts for each question type, model rotation, run modes |
| `research.py` | Web research, retries, the search tool fallback, cost tracking and the budget stop |
| `bot_helpers.py` | Start-up checks and the run summary banner, from the template |
| `tests/` | Unit tests for `research.py` and for the wiring in `main.py` |
| `.github/workflows/` | The four workflows described above |
| `.env.template` | Template for a local `.env` file, from the template. Its default suggests OpenRouter; this bot needs `ANTHROPIC_API_KEY` |
| `integrations/` | Optional extras from the template: the review tool, Keenable search and a LightningRod example |
| `docs/agentic_bot_spec.md` | Metaculus's suggested design for an agentic bot, from the template. Not implemented here |
| `main_with_no_framework.py` | The template's dependency-light example bot. Not used |
| `pyproject.toml`, `uv.lock` | Dependencies |

## Credits and license

Built on [Metaculus/metac-bot-template](https://github.com/Metaculus/metac-bot-template) and the [forecasting-tools](https://github.com/Metaculus/forecasting-tools) library. MIT license. See `LICENSE`.
