import json
import os
from typing import TypedDict
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

MAX_RETRIES = 2


class CopilotState(TypedDict):
    ticker: str
    spot_price: float
    expiration: str
    anomalies_json: str
    brief: str
    guardrail_passed: bool
    guardrail_notes: str
    retries: int


SYSTEM_PROMPT = """You are a Capital Markets Desk Assistant reviewing automated options chain anomaly alerts.
Rules:
1. Use ONLY the exact numbers provided in the JSON payload. NEVER calculate new prices, Greeks, or ratios yourself.
2. Output strictly 3 concise bullets (max 150 words total):
   - **What Flagged:** Summarize the key contract(s) and anomaly type(s) (wide/stale quote, unusual vol/OI, IV outlier).
   - **Likely Cause:** Note whether it looks more like a data-feed/liquidity artifact (e.g., zero bid, wide spread) or active positioning.
   - **Desk Action:** One concrete next check for a trader or data engineer.
3. No fluff, no greetings, no investment advice.
Output rules:
- Always cite the exact contractSymbol in parentheses next to every contract mentioned (e.g., AAPL260115C00250000).
- Never paraphrase, truncate, or invent a contractSymbol.
- If a contractSymbol is missing from the scanner data, explicitly state that it is unavailable."""


def get_llm():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not set in environment variables.")
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        temperature=0.0,
    )


def _normalize_sdk_content(content: object) -> str:
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(getattr(item, "text", str(item)))
        return "\n".join(p for p in parts if p).strip()
    return str(content or "").strip()


def analyst_node(state: CopilotState) -> dict:
    llm = get_llm()
    retries = state.get("retries", 0)
    retry_note = ""
    if retries > 0 and state.get("guardrail_notes"):
        retry_note = (
            f"\nPrevious attempt failed guardrail: {state['guardrail_notes']}. "
            "Fix that issue while keeping all rules and exact contractSymbols in parentheses."
        )

    user_prompt = (
        f"Ticker: {state['ticker']} | Spot: {state['spot_price']} | Expiration: {state['expiration']}\n"
        f"Anomalies JSON:\n{state['anomalies_json']}"
        f"{retry_note}"
    )

    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])
    brief = _normalize_sdk_content(response.content)
    return {"brief": brief}


def guardrail_node(state: CopilotState) -> dict:
    guard_llm = get_llm()
    draft = state.get("brief", "")
    anomalies_json = state.get("anomalies_json", "")

    guard_prompt = (
        "Check if BRIEF follows these rules against ANOMALIES_JSON:\n"
        "1. Every mentioned contract includes its exact contractSymbol in parentheses.\n"
        "2. No fabricated or altered contractSymbol appears.\n"
        "3. If a contractSymbol is absent from ANOMALIES_JSON, it says unavailable.\n"
        "4. Uses only numbers present in ANOMALIES_JSON / ticker context.\n\n"
        "Reply on line 1 with PASS or FAIL. On line 2, give a one-sentence reason.\n\n"
        f"ANOMALIES_JSON:\n{anomalies_json}\n\n"
        f"BRIEF:\n{draft}"
    )

    response = guard_llm.invoke([HumanMessage(content=guard_prompt)])
    text = _normalize_sdk_content(response.content)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first_line = lines[0].upper() if lines else ""
    passed = first_line.startswith("PASS")
    reason = lines[1] if len(lines) > 1 else ("OK" if passed else "Guardrail check failed.")

    return {
        "guardrail_passed": passed,
        "guardrail_notes": "" if passed else reason,
    }


def prepare_retry_node(state: CopilotState) -> dict:
    return {"retries": state.get("retries", 0) + 1}


def fallback_node(state: CopilotState) -> dict:
    note = state.get("guardrail_notes") or "Guardrail checks did not pass within retry limit."
    fallback_brief = (
        f"- **What Flagged:** Unable to verify exact contractSymbol formatting for {state['ticker']} "
        f"({state['expiration']}) after {state.get('retries', 0)} retries.\n"
        f"- **Likely Cause:** {note}\n"
        "- **Desk Action:** Inspect raw anomalies_json directly in data_engine.py before acting."
    )
    return {"brief": fallback_brief}


def route_after_guardrail(state: CopilotState) -> str:
    if state.get("guardrail_passed"):
        return "end"
    if state.get("retries", 0) < MAX_RETRIES:
        return "retry"
    return "fallback"


def build_copilot_graph():
    graph = StateGraph(CopilotState)
    graph.add_node("analyst", analyst_node)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("prepare_retry", prepare_retry_node)
    graph.add_node("fallback", fallback_node)

    graph.set_entry_point("analyst")
    graph.add_edge("analyst", "guardrail")
    graph.add_conditional_edges(
        "guardrail",
        route_after_guardrail,
        {
            "end": END,
            "retry": "prepare_retry",
            "fallback": "fallback",
        },
    )
    graph.add_edge("prepare_retry", "analyst")
    graph.add_edge("fallback", END)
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
        "retries": 0,
    }
    return app.invoke(initial_state)
