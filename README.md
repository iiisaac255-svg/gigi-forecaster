# gigi-forecaster

Autonomous Metaculus forecasting bot (bot account: gigi-forecaster).

Pipeline: poll tournament questions -> news evidence bundle (RSS firehose +
Currents/Guardian/Tavily search APIs + Hacker News + Polymarket public odds,
TF-IDF ranked) -> Gemini structured forecast, median of 3 runs ->
calibration shrinkage (logit 0.9 binary, uniform-mix MC, widened numeric
percentiles) -> submit forecast + rationale comment citing sources.

Fully autonomous: no human-in-the-loop input on live questions.
Supports binary / multiple_choice / numeric / discrete.

## Run

GitHub Actions runs every 20 minutes against the `minibench` tournament
(workflow_dispatch can target `bot-testing-area` with dry-run).

Required repo secrets (Settings -> Secrets and variables -> Actions):
- `METACULUS_TOKEN` (from metaculus.com account settings, bot token)
- `GEMINI_API_KEY`
- Optional: `CURRENTS_API_KEY`, `TAVILY_API_KEY`, `GUARDIAN_API_KEY`

Local: `pip install -r requirements.txt && python forecaster.py
--tournament bot-testing-area --limit 1 --dry-run`

`groundish/sources.py` is the RSS feed registry from
Just-Rice/groundish-news (MIT, see groundish/LICENSE).
