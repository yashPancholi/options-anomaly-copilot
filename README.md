# Options Anomaly Copilot

Commercial options-flow terminals and unusual-activity scanners charge monthly subscriptions for live tape feeds, sweep tags, and alert dashboards. This project isn't trying to out-feed them—it's a read-only scanner built to answer a narrower question: *can you summarize unusual options activity with an LLM without letting it hallucinate the numbers?*

## Why I Built It

Most AI market demos treat model prose as the source of truth. In options chains—where stale quotes, zero open interest, and missing implied volatility are normal—a fluent summary can easily misquote a contract or volume spike.

So I split the work in two:
- **Math stays deterministic:** Pull the chain, score anomalies, and clean up `NaN`/`Inf` values before any prompt is built.
- **Language stays accountable:** Let a LangGraph agent write a plain-English brief, then check its cited contract and counts back against the rows. If it drifts, retry; if it still fails, stamp the receipt as `needs_review`.

## How It's Built

- `data_engine.py` — Fetches calls and puts via `yfinance` (with a `fast_info` spot fallback), flags wide/stale quotes, volume-to-OI spikes, and IV outliers, and formats JSON-safe records.
- `agent.py` — Defines the `AnomalySummary` schema, Gemini runner with cached `models.list` discovery and `404` fallback, list-of-blocks response parsing, exact-match row verification, a LangGraph retry/fallback loop, and `DecisionReceipt` audit output.
- `app.py` — One-button Streamlit workflow (**Scan & Generate Brief**) with a sidebar auto-discover/override control, verification banner, an expandable **How this was checked** drawer, Plain English Mode, and Markdown/CSV exports.
- `docs/ARCHITECTURE.md` — Plain-English walkthrough, diagram, and glossary for non-technical readers.

## Proof It Works

- **Offline tests (`tests/`):** Zero-network `pytest` checks covering empty chains, `NaN`/`Inf` handling, spot fallbacks, retry-on-mismatch recovery, and fallback receipts.
- **CI (`.github/workflows/ci.yml`):** Runs `ruff check .`, `ruff format --check .`, and `PYTHONPATH=. python -m pytest -v` on pushes and PRs.

## Environment Variables

| Variable | Required | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `GOOGLE_API_KEY` | Yes (for AI brief) | None | Authenticates Gemini calls (`langchain-google-genai`) and live discovery (`google-genai`). |
| `GEMINI_MODEL` | No | Auto-discovered | Pins a Gemini model ID ahead of cached `models.list` discovery. |
| `GOOGLE_MODEL` | No | None | Secondary model override if `GEMINI_MODEL` is unset. |

When **Auto-discover Gemini model** is enabled in the sidebar (default), `agent.py` ranks available `generateContent` Gemini models, caches them in memory, and refreshes/falls back on `404` / `NOT_FOUND` errors.

## Quickstart

```bash
python -m pip install -r requirements.txt pytest ruff
export GOOGLE_API_KEY="your-google-api-key"
# Optional override:
# export GEMINI_MODEL="gemini-3.5-flash-lite"
PYTHONPATH=. python -m pytest -v
streamlit run app.py
```

## Disclaimer

For research, portfolio, and educational purposes only. Not financial or trading advice, not a recommendation to buy or sell any security, and not an order-execution system.
