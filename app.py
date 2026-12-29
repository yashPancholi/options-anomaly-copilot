"""
What this does: Fetches options anomalies, generates a plain-English AI brief,
and shows a deterministic verification receipt in a single scan.
Why it exists: One button to keep scans readable and effortless while the receipt
proves every cited contract, volume, and open-interest number against source rows.
Analogy: A single-button scanner that prints both the table and the audited receipt.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import streamlit as st

from agent import AnomalySummary, DecisionReceipt, run_copilot
from data_engine import detect_anomalies, get_options_chain, records_to_json_safe

DISCLAIMER_TEXT = (
    "For research, portfolio, and educational purposes only. "
    "Not financial advice, trading signals, or an order-execution system."
)

st.set_page_config(page_title="Options Anomaly Copilot", layout="wide")
st.title("Options & Volatility Anomaly Copilot")
st.caption("Deterministic Engine + LangGraph Desk Brief (Single-Step Scan)")

if "scan_data" not in st.session_state:
    st.session_state.scan_data = None


def _render_receipt_banner(summary: AnomalySummary, receipt: DecisionReceipt) -> None:
    if receipt.status == "verified":
        st.success(
            f"**Verified** — {summary.headline} "
            f"(attempts: {receipt.attempts_used}/{receipt.max_retries + 1})"
        )
    else:
        st.warning(
            f"**Needs Review** — {summary.headline} "
            f"({receipt.fallback_reason or 'Fallback brief used after retry limit.'})"
        )


def _render_checks_drawer(receipt: DecisionReceipt) -> None:
    with st.expander("How this was checked (Decision Receipt)", expanded=False):
        st.caption(DISCLAIMER_TEXT)
        st.caption(f"Checked at (UTC): {receipt.checked_at_utc}")
        st.write(
            f"Status: `{receipt.status}` | Attempts used: `{receipt.attempts_used}` "
            f"| Max retries: `{receipt.max_retries}`"
        )
        for check in receipt.checks:
            label = "PASS" if check.passed else "FAIL"
            st.markdown(f"- **[{label}] `{check.name}`:** {check.detail}")
        if receipt.fallback_reason and not receipt.checks:
            st.markdown(f"- **Detail:** {receipt.fallback_reason}")


def _build_markdown_export(scan: dict[str, Any]) -> str:
    anomalies: pd.DataFrame = scan["anomalies"]
    summary: AnomalySummary = scan["summary"]
    receipt: DecisionReceipt = scan["receipt"]

    lines = [
        f"# {scan['ticker']} Options Anomaly Brief ({scan['exp']})",
        f"- **Spot Price:** ${scan['spot']:,.2f}",
        f"- **Flagged Contracts:** {len(anomalies)}",
        f"- **Receipt Status:** `{receipt.status}`",
        f"- **Headline:** {summary.headline}",
        f"- **Contract:** `{summary.contract_symbol}` ({summary.direction_bias}, confidence: {summary.confidence})",
        f"- **Plain Summary:** {summary.plain_summary}",
        f"- **Risk Note:** {summary.risk_note}",
        "",
        "## Top Flagged Contracts",
    ]
    for row in records_to_json_safe(anomalies, limit=10):
        lines.append(
            f"- `{row.get('contractSymbol')}` ({row.get('type')}) | "
            f"strike={row.get('strike')} | vol={row.get('volume')} | "
            f"oi={row.get('openInterest')} | flags={row.get('anomaly_flags')}"
        )
    lines.extend(["", f"*{DISCLAIMER_TEXT}*"])
    return "\n".join(lines)


def _error_brief(
    ticker: str, headline: str, detail: str
) -> tuple[AnomalySummary, DecisionReceipt]:
    summary = AnomalySummary(
        contract_symbol="UNVERIFIED",
        direction_bias="neutral_hedge",
        cited_volume=0,
        cited_open_interest=0,
        confidence="low",
        headline=f"{ticker}: {headline}",
        plain_summary="Automated brief was skipped; inspect the raw anomalies table below.",
        risk_note=detail,
    )
    return summary, DecisionReceipt(
        status="needs_review",
        attempts_used=0,
        max_retries=2,
        checks=[],
        fallback_reason=detail,
    )


with st.sidebar:
    st.header("Parameters")
    ticker = st.text_input("Ticker", value="SPY").upper().strip() or "SPY"
    exp_idx = st.number_input(
        "Expiration Index (0 = nearest)", min_value=0, max_value=10, value=0
    )
    max_spread = st.slider("Max Bid-Ask Spread %", 0.05, 0.50, 0.15, 0.05)
    vol_oi_thresh = st.slider("Min Volume / OI Ratio", 1.0, 10.0, 3.0, 0.5)
    iv_z_thresh = st.slider("IV Z-Score Threshold", 1.0, 4.0, 2.0, 0.25)
    plain_english = st.toggle("Plain English Mode", value=True)
    include_ai_brief = st.toggle("Include AI Brief on Scan", value=True)
    auto_gemini_model = st.toggle("Auto-discover Gemini model", value=True)
    gemini_model: str | None = None
    if not auto_gemini_model:
        typed_model = st.text_input(
            "Gemini Model Override",
            value=os.getenv("GEMINI_MODEL", ""),
            placeholder="e.g. gemini-3.5-flash-lite",
        ).strip()
        gemini_model = typed_model or None

    run_btn = st.button("Scan & Generate Brief", type="primary")

if run_btn:
    with st.spinner(f"Scanning {ticker} options chain and verifying brief..."):
        try:
            df, exp, spot = get_options_chain(ticker, int(exp_idx))
            anomalies = detect_anomalies(df, max_spread, vol_oi_thresh, iv_z_thresh)
            records = records_to_json_safe(anomalies, limit=10)

            if not include_ai_brief:
                summary, receipt = _error_brief(
                    ticker,
                    "AI brief skipped",
                    "Disabled in sidebar toggle.",
                )
            else:
                try:
                    summary, receipt = run_copilot(ticker, records)
                except (RuntimeError, ValueError, TypeError, KeyError, OSError):
                    summary, receipt = run_copilot(
                        ticker,
                        records,
                        model_name=gemini_model,
                    )

            st.session_state.scan_data = {
                "ticker": ticker,
                "spot": spot,
                "exp": exp,
                "anomalies": anomalies,
                "summary": summary,
                "receipt": receipt,
            }
        except (RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
            st.error(f"Error fetching data: {exc}")

scan = st.session_state.scan_data
if scan is not None:
    anomalies: pd.DataFrame = scan["anomalies"]
    summary: AnomalySummary = scan["summary"]
    receipt: DecisionReceipt = scan["receipt"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ticker", scan["ticker"])
    c2.metric("Spot Price", f"${scan['spot']:,.2f}")
    c3.metric("Expiration", scan["exp"])
    c4.metric("Flagged Contracts", len(anomalies))

    _render_receipt_banner(summary, receipt)
    _render_checks_drawer(receipt)

    if plain_english:
        st.markdown(f"**{summary.headline}**")
        st.write(summary.plain_summary)
        st.markdown(f"**Watch out for:** {summary.risk_note}")
    else:
        st.code(json.dumps(summary.model_dump(), indent=2), language="json")

    st.subheader("Flagged Anomalies")
    st.dataframe(anomalies, use_container_width=True)

    st.divider()
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Markdown Brief",
            data=_build_markdown_export(scan),
            file_name=f"{scan['ticker'].lower()}_anomaly_brief.md",
            mime="text/markdown",
        )
    with dl2:
        st.download_button(
            "Download CSV Table",
            data=anomalies.to_csv(index=False),
            file_name=f"{scan['ticker'].lower()}_anomalies.csv",
            mime="text/csv",
        )

st.divider()
st.caption(DISCLAIMER_TEXT)
