import os
import json
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage


class CopilotState(TypedDict):
    ticker: str
    spot_price: float
    expiration: str
    anomalies_json: str
    brief: str
    guardrail_passed: bool
    guardrail_notes: str


SYSTEM_PROMPT = """You are a Capital Markets Desk Assistant reviewing automated options chain anomaly alerts.
Rules:
1. Use ONLY the exact numbers provided in the JSON payload. NEVER calculate new prices, Greeks, or ratios yourself.
2. Output strictly 3 concise bullets (max 150 words total):
   - **What Flagged:** Summarize the key contract(s) and anomaly type(s) (wide/stale quote, unusual vol/OI, IV outlier).
   - **Likely Cause:** Note whether it looks more like a data-feed/liquidity artifact (e.g., zero bid, wide spread) or active positioning.
   - **Desk Action:** One concrete next check for a trader or data engineer.
3. No fluff, no greetings, no investment advice."""


def get_llm():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not set in environment variables.")
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        temperature=0.0,
    )


def analyst_node(state: CopilotState) -> CopilotState:
    llm = get_llm()
    user_msg = (
        f"Ticker: {state['ticker']} | Spot: ${state['spot_price']:,.2f} | "
        f"Expiration: {state['expiration']}\n"
        f"Flagged Anomalies JSON:\n{state['anomalies_json']}"
    )
    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_msg),
    ])

    raw = response.content
    if isinstance(raw, list):
        text = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in raw
        )
    else:
        text = str(raw)

    state["brief"] = text.strip()
    return state


def guardrail_node(state: CopilotState) -> CopilotState:
    raw = state.get("brief", "")
    text = (
        " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in raw
        )
        if isinstance(raw, list)
        else str(raw)
    )
    word_count = len(text.split())
    notes: List[str] = []
    passed = True

    if word_count > 180:
        passed = False
        notes.append(f"Brief exceeded word budget ({word_count} words).")

    if "buy" in text.lower() or "sell" in text.lower():
        notes.append("Review: output contains trade-direction words ('buy'/'sell').")

    state["brief"] = text.strip()
    state["guardrail_passed"] = passed
    state["guardrail_notes"] = " | ".join(notes) if notes else f"PASS ({word_count} words)"
    return state


def build_copilot_graph():
    graph = StateGraph(CopilotState)
    graph.add_node("analyst", analyst_node)
    graph.add_node("guardrail", guardrail_node)

    graph.set_entry_point("analyst")
    graph.add_edge("analyst", "guardrail")
    graph.add_edge("guardrail", END)
    return graph.compile()


def run_anomaly_brief(ticker: str, spot_price: float, expiration: str, records: list) -> dict:
    app = build_copilot_graph()
    initial_state: CopilotState = {
        "ticker": ticker,
        "spot_price": spot_price,
        "expiration": expiration,
        "anomalies_json": json.dumps(records[:10], indent=2),
        "brief": "",
        "guardrail_passed": False,
        "guardrail_notes": "",
    }
    return app.invoke(initial_state)