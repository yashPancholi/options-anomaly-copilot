# Architecture (Plain-English Guide)

`options-anomaly-copilot` scans stock options activity for unusual volume compared to open interest, then asks an AI analyst to write a short brief—**only after** deterministic code checks the numbers against the raw data.

## How Data Flows

```mermaid
flowchart LR
    A["yfinance Market Data"] --> B["data_engine.py<br/>(Fetch & Clean Rows)"]
    B --> C["agent.py<br/>(LangGraph + Schema)"]
    C --> D["Deterministic Verifier<br/>(Symbol, Volume, OI Match)"]
    D -->|Pass| E["app.py<br/>(Receipt Card + Export)"]
    D -->|Retry up to 2x| C
    D -->|Still Mismatched| F["Safe Fallback<br/>(Needs Review)"]
    F --> E
