import streamlit as st
from agent import run_anomaly_brief
from data_engine import detect_anomalies, get_options_chain, records_to_json_safe

st.set_page_config(page_title="Options Anomaly Copilot", layout="wide")
st.title("Options & Volatility Anomaly Copilot")
st.caption("Milestone 2: Deterministic Engine + LangGraph Desk Brief")

for key, default in [
    ("scan_data", None),
    ("brief_result", None),
    ("brief_error", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Parameters")
    ticker = st.text_input("Ticker", value="SPY").upper().strip()
    exp_idx = st.number_input(
        "Expiration Index (0 = nearest)", min_value=0, max_value=10, value=0
    )
    max_spread = st.slider("Max Bid-Ask Spread %", 0.05, 0.50, 0.15, 0.05)
    vol_oi_thresh = st.slider("Min Volume / OI Ratio", 1.0, 10.0, 3.0, 0.5)
    iv_z_thresh = st.slider("IV Z-Score Threshold", 1.0, 4.0, 2.0, 0.25)
    run_btn = st.button("Scan Options Chain", type="primary")

if run_btn:
    with st.spinner(f"Fetching options chain for {ticker}..."):
        try:
            df, exp, spot = get_options_chain(ticker, int(exp_idx))
            anomalies = detect_anomalies(df, max_spread, vol_oi_thresh, iv_z_thresh)
            st.session_state.scan_data = {
                "ticker": ticker,
                "spot": spot,
                "exp": exp,
                "anomalies": anomalies,
            }
            st.session_state.brief_result = None
            st.session_state.brief_error = None
        except Exception as e:
            st.error(f"Error fetching data: {e}")

scan = st.session_state.scan_data
if scan is not None:
    anomalies = scan["anomalies"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ticker", scan["ticker"])
    c2.metric("Spot Price", f"${scan['spot']:,.2f}")
    c3.metric("Expiration", scan["exp"])
    c4.metric("Flagged Contracts", len(anomalies))

    st.subheader("Flagged Anomalies")
    st.dataframe(anomalies, use_container_width=True)

    st.divider()
    st.subheader("Milestone 2: LangGraph Desk Brief")
    if st.button("Generate AI Desk Brief"):
        with st.spinner("Running LangGraph analyst + guardrail nodes..."):
            try:
                records = records_to_json_safe(anomalies, limit=10)
                st.session_state.brief_result = run_anomaly_brief(
                    scan["ticker"], scan["spot"], scan["exp"], records
                )
                st.session_state.brief_error = None
            except Exception as e:
                st.session_state.brief_error = str(e)

    if st.session_state.brief_error:
        st.error(f"Agent error: {st.session_state.brief_error}")

    if st.session_state.brief_result:
        res = st.session_state.brief_result
        st.markdown(res["brief"])
        passed = bool(res.get("guardrail_passed"))
        retries = res.get("retries", 0)
        notes = res.get("guardrail_notes") or (
            "Passed exact contractSymbol and payload checks."
            if passed
            else "Fallback brief used after retry limit."
        )
        if passed:
            st.success(f"Guardrail Check: {notes} (retries: {retries})")
        else:
            st.warning(f"Guardrail Check: {notes} (retries: {retries})")
