"""
What this does: Turns raw options-chain rows into a short plain-English brief.
Why it exists: Language models can misread tickers or invent numbers; this module
forces a strict structure and checks every cited figure against the source table.
Analogy: A fact-checker + receipt stapler sitting between the analyst and the screen.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError

DEFAULT_MAX_RETRIES = 2


class AnomalySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Verified facts (must match data_engine rows)
    contract_symbol: str = Field(..., min_length=1)
    direction_bias: Literal["bullish", "bearish", "neutral_hedge"]
    cited_volume: int = Field(..., ge=0)
    cited_open_interest: int = Field(..., ge=0)
    confidence: Literal["low", "medium", "high"]

    # Plain-English fields for non-technical readers
    headline: str = Field(..., min_length=5, max_length=160)
    plain_summary: str = Field(..., min_length=10, max_length=600)
    risk_note: str = Field(..., min_length=10, max_length=400)


@dataclass
class VerificationCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class DecisionReceipt:
    status: Literal["verified", "needs_review"]
    attempts_used: int
    max_retries: int
    checks: list[VerificationCheck] = field(default_factory=list)
    fallback_reason: str | None = None
    checked_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


# Callable contract: takes (prompt, system_prompt) and returns a dict or JSON string
LLMRunner = Callable[[str, str], dict[str, Any] | str]


class _GraphState(TypedDict, total=False):
    ticker: str
    rows: list[dict[str, Any]]
    chain_index: dict[str, dict[str, Any]]
    max_retries: int
    attempts: int
    feedback: str
    candidate_raw: dict[str, Any] | str | None
    summary: AnomalySummary | None
    checks: list[VerificationCheck]
    receipt: DecisionReceipt
    llm_runner: LLMRunner


def build_chain_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index source option rows by normalized contractSymbol for O(1) lookup."""
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        symbol = str(row.get("contractSymbol", "")).strip().upper()
        if symbol:
            index[symbol] = row
    return index


def verify_summary_against_rows(
    summary: AnomalySummary,
    chain_index: dict[str, dict[str, Any]],
) -> list[VerificationCheck]:
    """Deterministically verify cited contract, volume, and OI against source rows."""
    checks: list[VerificationCheck] = []
    symbol = summary.contract_symbol.strip().upper()
    row = chain_index.get(symbol)

    if row is None:
        checks.append(
            VerificationCheck(
                name="symbol_exists",
                passed=False,
                detail=f"Contract '{symbol}' was not found in fetched options rows.",
            )
        )
        return checks

    checks.append(
        VerificationCheck(
            name="symbol_exists",
            passed=True,
            detail=f"Matched contract '{symbol}' in source payload.",
        )
    )

    actual_volume = int(row.get("volume") or 0)
    vol_ok = summary.cited_volume == actual_volume
    checks.append(
        VerificationCheck(
            name="volume_matches_source",
            passed=vol_ok,
            detail=(
                f"Volume matched ({actual_volume})."
                if vol_ok
                else f"Cited volume {summary.cited_volume} != source {actual_volume}."
            ),
        )
    )

    actual_oi = int(row.get("openInterest") or 0)
    oi_ok = summary.cited_open_interest == actual_oi
    checks.append(
        VerificationCheck(
            name="open_interest_matches_source",
            passed=oi_ok,
            detail=(
                f"Open interest matched ({actual_oi})."
                if oi_ok
                else f"Cited OI {summary.cited_open_interest} != source {actual_oi}."
            ),
        )
    )

    return checks


def _parse_candidate(
    raw: dict[str, Any] | str | None,
) -> tuple[AnomalySummary | None, str | None]:
    if raw is None:
        return None, "Model returned an empty response."
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON from model: {exc}"
    elif isinstance(raw, dict):
        payload = raw
    elif isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], (dict, str)):
        return _parse_candidate(raw[0])
    else:
        return None, f"Unsupported model output type: {type(raw).__name__}"

    try:
        return AnomalySummary.model_validate(payload), None
    except ValidationError as exc:
        return None, f"Schema validation failed: {exc.errors()[0]['msg']}"


_MODEL_CACHE_TTL_SECONDS = 3600.0
_DISCOVERED_MODEL_CACHE: dict[str, tuple[float, list[str]]] = {}
_MODEL_PREFERENCE_ORDER: tuple[str, ...] = ("flash-lite", "flash", "pro")


def _rank_gemini_models(model_ids: Sequence[str]) -> list[str]:
    """Rank discovered Gemini models with fast tiers first and newer IDs ahead."""
    candidates = [
        m.removeprefix("models/")
        for m in model_ids
        if "gemini" in m.lower() and "embedding" not in m.lower()
    ]
    grouped: dict[tuple[int, int], list[str]] = {}
    for name in sorted(set(candidates)):
        lower = name.lower()
        tier = next(
            (i for i, token in enumerate(_MODEL_PREFERENCE_ORDER) if token in lower),
            len(_MODEL_PREFERENCE_ORDER),
        )
        is_preview = 1 if ("preview" in lower or "exp" in lower) else 0
        grouped.setdefault((tier, is_preview), []).append(name)

    ordered: list[str] = []
    for key in sorted(grouped):
        ordered.extend(reversed(grouped[key]))
    return ordered


def resolve_gemini_models(
    api_key: str,
    *,
    explicit_model: str | None = None,
    force_refresh: bool = False,
) -> list[str]:
    """Resolve candidate Gemini models: explicit/env override first, then cached discovery."""
    env_model = (
        explicit_model or os.getenv("GEMINI_MODEL") or os.getenv("GOOGLE_MODEL") or ""
    ).strip()

    now = time.monotonic()
    cache_key = api_key[-8:]
    cached = _DISCOVERED_MODEL_CACHE.get(cache_key)

    if not force_refresh and cached and (now - cached[0]) < _MODEL_CACHE_TTL_SECONDS:
        discovered = list(cached[1])
    else:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            names: list[str] = []
            for model in client.models.list():
                actions = getattr(model, "supported_actions", None) or []
                if not actions or "generateContent" in actions:
                    raw_name = getattr(model, "name", "") or ""
                    if raw_name:
                        names.append(raw_name)
            discovered = _rank_gemini_models(names)
            if discovered:
                _DISCOVERED_MODEL_CACHE[cache_key] = (now, discovered)
        except (RuntimeError, ValueError, TypeError, OSError):
            discovered = list(cached[1]) if cached else []

    candidates: list[str] = []
    if env_model:
        candidates.append(env_model.removeprefix("models/"))
    for name in discovered:
        if name not in candidates:
            candidates.append(name)

    if not candidates:
        raise RuntimeError(
            "Could not discover any Gemini models; set GEMINI_MODEL explicitly."
        )
    return candidates


def _build_default_gemini_runner(model_name: str | None = None) -> LLMRunner:
    """Default LangChain/Gemini runner using live model discovery and 404 fallback."""
    api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()

    def _runner(prompt: str, system_prompt: str) -> dict[str, Any]:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not api_key:
            raise RuntimeError("Missing GOOGLE_API_KEY in environment.")

        candidates = resolve_gemini_models(api_key, explicit_model=model_name)
        last_err: Exception | None = None

        for refreshed in (False, True):
            if refreshed:
                candidates = resolve_gemini_models(
                    api_key, explicit_model=model_name, force_refresh=True
                )
            for candidate in candidates:
                try:
                    llm = ChatGoogleGenerativeAI(
                        model=candidate,
                        temperature=0,
                        api_key=api_key,
                        model_kwargs={"response_mime_type": "application/json"},
                    )
                    response = llm.invoke(
                        [
                            SystemMessage(content=system_prompt),
                            HumanMessage(content=prompt),
                        ]
                    )
                    raw_content = response.content
                    if isinstance(raw_content, str):
                        text = raw_content
                    elif isinstance(raw_content, list):
                        parts: list[str] = []
                        for block in raw_content:
                            if isinstance(block, str):
                                parts.append(block)
                            elif isinstance(block, dict):
                                if block.get("type") == "thinking":
                                    continue
                                if isinstance(block.get("text"), str):
                                    parts.append(block["text"])
                        text = "\n".join(parts)
                    else:
                        text = json.dumps(raw_content)

                    cleaned = text.strip()
                    if not cleaned:
                        raise ValueError("Gemini returned empty text content.")
                    if cleaned.startswith("```"):
                        lines = [
                            line
                            for line in cleaned.splitlines()
                            if not line.startswith("```")
                        ]
                        cleaned = "\n".join(lines).strip()
                    parsed = json.loads(cleaned)
                    if (
                        isinstance(parsed, list)
                        and len(parsed) == 1
                        and isinstance(parsed[0], dict)
                    ):
                        return parsed[0]
                    if not isinstance(parsed, dict):
                        raise TypeError(
                            f"Expected JSON object from Gemini, got {type(parsed).__name__}."
                        )
                    return parsed
                except (RuntimeError, ValueError, TypeError, OSError) as exc:
                    last_err = exc
                    msg = str(exc)
                    is_not_found = (
                        "404" in msg
                        or "NOT_FOUND" in msg
                        or "ModelNotFound" in type(exc).__name__
                    )
                    if is_not_found:
                        continue
                    raise

        if last_err is not None:
            raise last_err
        raise RuntimeError("No Gemini model succeeded.")

    return _runner


def _prepare_context(state: _GraphState) -> _GraphState:
    rows = state.get("rows") or []
    return {
        "chain_index": build_chain_index(rows),
        "attempts": 0,
        "feedback": "",
        "checks": [],
    }


def _route_after_prepare(
    state: _GraphState,
) -> Literal["safe_fallback", "generate_summary"]:
    if not (state.get("rows") or []):
        return "safe_fallback"
    return "generate_summary"


def _generate_summary(state: _GraphState) -> _GraphState:
    attempts = state.get("attempts", 0) + 1
    ticker = state.get("ticker", "UNKNOWN")
    rows = state.get("rows") or []
    feedback = state.get("feedback", "")

    system_prompt = (
        "You are an options flow analyst writing plain-English briefs for non-traders. "
        "Return ONLY a JSON object matching these exact keys: "
        "contract_symbol, direction_bias ('bullish'|'bearish'|'neutral_hedge'), "
        "cited_volume (int), cited_open_interest (int), "
        "confidence ('low'|'medium'|'high'), headline, plain_summary, risk_note. "
        "Never invent symbols, volumes, or open interest outside the provided rows."
    )

    prompt_parts = [
        f"Ticker: {ticker}",
        f"Source rows (JSON): {json.dumps(rows[:25], default=str)}",
    ]
    if feedback:
        prompt_parts.append(
            f"Previous attempt failed checks. Fix these issues: {feedback}"
        )

    llm_runner = state["llm_runner"]
    raw_output = llm_runner("\n\n".join(prompt_parts), system_prompt)

    return {
        "attempts": attempts,
        "candidate_raw": raw_output,
    }


def _verify_output(state: _GraphState) -> _GraphState:
    summary, parse_error = _parse_candidate(state.get("candidate_raw"))
    chain_index = state.get("chain_index") or {}

    if summary is None:
        check = VerificationCheck(
            name="schema_valid",
            passed=False,
            detail=parse_error or "Failed to parse summary.",
        )
        return {
            "summary": None,
            "checks": [check],
            "feedback": check.detail,
        }

    checks = verify_summary_against_rows(summary, chain_index)
    failed = [c for c in checks if not c.passed]

    if failed:
        feedback = "; ".join(f"{c.name}: {c.detail}" for c in failed)
        return {
            "summary": summary,
            "checks": checks,
            "feedback": feedback,
        }

    max_retries = state.get("max_retries", DEFAULT_MAX_RETRIES)
    attempts = state.get("attempts", 1)
    receipt = DecisionReceipt(
        status="verified",
        attempts_used=attempts,
        max_retries=max_retries,
        checks=checks,
        fallback_reason=None,
    )
    return {
        "summary": summary,
        "checks": checks,
        "feedback": "",
        "receipt": receipt,
    }


def _route_after_verify(
    state: _GraphState,
) -> Literal["done", "generate_summary", "safe_fallback"]:
    receipt = state.get("receipt")
    if receipt is not None and receipt.status == "verified":
        return "done"

    attempts = state.get("attempts", 0)
    max_retries = state.get("max_retries", DEFAULT_MAX_RETRIES)
    if attempts <= max_retries:
        return "generate_summary"
    return "safe_fallback"


def _safe_fallback(state: _GraphState) -> _GraphState:
    ticker = state.get("ticker", "UNKNOWN")
    rows = state.get("rows") or []
    max_retries = state.get("max_retries", DEFAULT_MAX_RETRIES)
    attempts = state.get("attempts", 0)
    checks = list(state.get("checks") or [])

    if not rows:
        reason = f"No unusual options contracts were returned for {ticker}."
        checks.append(
            VerificationCheck(
                name="non_empty_chain",
                passed=False,
                detail=reason,
            )
        )
    else:
        reason = (
            state.get("feedback")
            or "Could not verify cited figures against source rows."
        )

    fallback_summary = AnomalySummary(
        contract_symbol="UNVERIFIED",
        direction_bias="neutral_hedge",
        cited_volume=0,
        cited_open_interest=0,
        confidence="low",
        headline=f"{ticker}: Unverified—skipped automated summary",
        plain_summary=(
            "Automated checks could not confirm a contract and its volume/open-interest "
            "numbers against the fetched data, so no directional claim is shown."
        ),
        risk_note=(
            "Treat this scan as unconfirmed. Review the raw options table directly "
            "or retry when fresh market data is available."
        ),
    )

    receipt = DecisionReceipt(
        status="needs_review",
        attempts_used=attempts,
        max_retries=max_retries,
        checks=checks,
        fallback_reason=reason,
    )
    return {
        "summary": fallback_summary,
        "receipt": receipt,
    }


def build_copilot_graph():
    """Compile the LangGraph workflow for verified options-anomaly summaries."""
    graph = StateGraph(_GraphState)
    graph.add_node("prepare_context", _prepare_context)
    graph.add_node("generate_summary", _generate_summary)
    graph.add_node("verify_output", _verify_output)
    graph.add_node("safe_fallback", _safe_fallback)

    graph.add_edge(START, "prepare_context")
    graph.add_conditional_edges(
        "prepare_context",
        _route_after_prepare,
        {
            "safe_fallback": "safe_fallback",
            "generate_summary": "generate_summary",
        },
    )
    graph.add_edge("generate_summary", "verify_output")
    graph.add_conditional_edges(
        "verify_output",
        _route_after_verify,
        {
            "done": END,
            "generate_summary": "generate_summary",
            "safe_fallback": "safe_fallback",
        },
    )
    graph.add_edge("safe_fallback", END)
    return graph.compile()


_COMPILED_GRAPH = build_copilot_graph()


def run_copilot(
    ticker: str,
    rows: list[dict[str, Any]],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    model_name: str | None = None,
    llm_runner: LLMRunner | None = None,
) -> tuple[AnomalySummary, DecisionReceipt]:
    """Run the verified copilot pipeline and return (summary, receipt)."""
    initial_state: _GraphState = {
        "ticker": ticker.strip().upper(),
        "rows": rows,
        "max_retries": max_retries,
        "llm_runner": llm_runner or _build_default_gemini_runner(model_name),
    }
    final_state = _COMPILED_GRAPH.invoke(initial_state)
    return final_state["summary"], final_state["receipt"]
