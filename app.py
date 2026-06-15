"""
╔══════════════════════════════════════════════════════════════════╗
║     S³ — Multi-Leg Stock Selection System                       ║
║     NIFTY Threshold Entry/Exit + Window-Based Stock Selection    ║
╚══════════════════════════════════════════════════════════════════╝

Run:  streamlit run app.py
"""
from __future__ import annotations

import sys
import os
import warnings
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# ── local modules ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from core.data_loader    import load_phases, load_nifty, load_all_stocks, validate_files
from core.phase_engine   import compute_all_phase_returns, quartile_label
from core.investment_analysis import (
    compute_investment_analysis, fmt_inr, fmt_inr_full,
)
from core.momentum_engine import run_momentum
from export.momentum_exporter import generate_momentum_excel
from export.momentum_interactive import generate_momentum_interactive_excel


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="S³ Momentum System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1rem; padding-bottom: 2rem; max-width: 1400px; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A0A18 0%, #0D0D22 100%);
    border-right: 1px solid #1E1E3A;
}
button[data-baseweb="tab"] {
    font-size: 0.84rem; font-weight: 600; color: #8B9DB5; padding: 8px 18px;
}
button[data-baseweb="tab"]:hover { color: #A89FFF !important; }
button[data-baseweb="tab"][aria-selected="true"] {
    color: #6C63FF !important;
    border-bottom: 3px solid #6C63FF !important;
    background: rgba(108,99,255,0.06) !important;
}
[data-testid="metric-container"] {
    background: linear-gradient(135deg, rgba(108,99,255,0.09) 0%, rgba(0,200,150,0.05) 100%);
    border: 1px solid rgba(108,99,255,0.22);
    border-radius: 12px; padding: 16px 20px;
}
[data-testid="stMetricLabel"] {
    font-size: 0.76rem; color: #8B9DB5; font-weight: 600;
    letter-spacing: 0.04em; text-transform: uppercase;
}
[data-testid="stMetricValue"] { font-size: 1.45rem; font-weight: 800; color: #E8E4FF; }
.sec {
    font-size: 1rem; font-weight: 700; color: #C9B7FF;
    border-left: 4px solid #6C63FF; padding: 4px 12px;
    margin: 18px 0 10px; background: rgba(108,99,255,0.04); border-radius: 0 6px 6px 0;
}
.card {
    background: rgba(108,99,255,0.06); border: 1px solid rgba(108,99,255,0.18);
    border-radius: 10px; padding: 14px 18px; margin: 6px 0; line-height: 1.7;
}
.logo-text {
    font-size: 2.2rem; font-weight: 900;
    background: linear-gradient(135deg, #6C63FF 0%, #00C896 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em;
}
.logo-sub { font-size: 0.78rem; color: #8B9DB5; margin-top: -4px; letter-spacing: 0.03em; }
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6C63FF, #8B5CF6) !important;
    border: none !important; border-radius: 8px !important; font-weight: 700 !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _ss(k, v):
    if k not in st.session_state:
        st.session_state[k] = v
    return st.session_state[k]

def _fmt(v, decimals=2, suffix=""):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    return f"{v:+.{decimals}f}{suffix}" if suffix == "%" else f"{v:.{decimals}f}"

def _color(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "gray"
    return "normal" if v >= 0 else "inverse"

def _section(txt):
    st.markdown(f'<div class="sec">{txt}</div>', unsafe_allow_html=True)

def _card(txt):
    st.markdown(f'<div class="card">{txt}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown('<div class="logo-text">S³</div>', unsafe_allow_html=True)
    st.markdown('<div class="logo-sub">Momentum Investment System</div>', unsafe_allow_html=True)
    st.divider()

    st.markdown("#### 📁 Upload Data Files")
    dates_file = st.file_uploader(
        "Dates.xlsx  (Market Phases + NIFTY)",
        type=["xlsx"], key="dates_file",
        help="Sheet 1: Phase schedule (Trade, Entry Date, Exit Date). Sheet 2 'NF': NIFTY daily closes."
    )
    data_file = st.file_uploader(
        "Data.xlsx  (Stock Universe)",
        type=["xlsx"], key="data_file",
        help="One sheet per stock. Columns: Date, Close, Aux2."
    )
    st.divider()

    # ── Strategy mode selector ────────────────────────────────────────────────
    strategy_mode = "Momentum Based Investment"

    if dates_file and data_file and strategy_mode == "Momentum Based Investment":
        st.markdown("#### ⚙️ Momentum Configuration")

        mom_leg_count = 2
        mom_pattern = ["Rise", "Fall"]
        mom_vol_pct = 25
        mom_vol_filter = "off"
        mom_vol_filter_n = 50
        mom_vf_windows = []
        mom_vol_filter_lookback = 100

        # ── Ranking Metric (dropdown) ─────────────────────────────────────────
        st.caption("**Ranking Metric**")
        mom_metric_label = st.selectbox(
            "Rank stocks by",
            ["ROC", "Volatility", "ROC*Vol", "Both (ROC ∩ Volatility)", "ROC / Volatility",
             "Beta (NIFTY Correlation)", "Beta / Volatility", "Beta × Volatility",
             "Std Dev / Downside Vol",
             "Off (volatility filter only)"],
            key="mom_metric",
            help="ROC: rank by leg return. Volatility: rank by annualised leg vol. "
                 "ROC*Vol: product score. Both: ROC Top-N ∩ Vol Top-N. "
                 "ROC/Volatility: rank by ROC divided by vol (Sharpe-style). "
                 "Beta (NIFTY Correlation): rank by OLS beta of stock vs NIFTY daily ln-returns "
                 "(base day prepended so window-start return is included). "
                 "Beta/Volatility: rank by beta divided by vol — high β per unit of risk. "
                 "Beta×Volatility: rank by beta multiplied by vol — combined market exposure + risk. "
                 "Bottom-N selects lowest-beta stocks — most defensive / least market-correlated. "
                 "Off: basket from volatility filter only, no leg ranking.")
        mom_metric = ("roc" if mom_metric_label == "ROC"
                      else "vol" if mom_metric_label == "Volatility"
                      else "volxroc" if mom_metric_label == "ROC*Vol"
                      else "both" if mom_metric_label.startswith("Both")
                      else "roc_over_vol" if mom_metric_label.startswith("ROC /")
                      else "beta_over_vol" if mom_metric_label == "Beta / Volatility"
                      else "beta_x_vol" if mom_metric_label == "Beta × Volatility"
                      else "sd_over_dv" if mom_metric_label == "Std Dev / Downside Vol"
                      else "beta" if mom_metric_label.startswith("Beta")
                      else "off")
        mom_vol_dir = "low"

        # ── Volatility type ───────────────────────────────────────────────────
        if mom_metric in ("vol", "both", "volxroc", "roc_over_vol", "off", "beta_over_vol", "beta_x_vol"):
            mom_vol_type_lbl = st.selectbox(
                "Volatility type",
                ["Standard (annualised ln vol)", "Downside Volatility"],
                key="mom_vol_type",
                help="Standard: annualised std of ln daily returns. "
                     "Downside: only negative log-returns used (zero replaces positives), "
                     "then sqrt(mean of squared negatives) × sqrt(252).")
            mom_vol_type = "downside" if "Downside" in mom_vol_type_lbl else "standard"
        else:
            mom_vol_type = "standard"

        if mom_metric in ("vol", "both", "roc_over_vol"):
            _vd = st.radio("Volatility direction", ["Calmest (low)", "Most volatile (high)"],
                           key="mom_vol_dir_r", horizontal=True,
                           help="Low keeps calmest N; High keeps most volatile N.")
            mom_vol_dir = "low" if _vd.startswith("Calmest") else "high"

        # Beta info box — describes Top-N vs Bottom-N behaviour
        if mom_metric in ("beta", "beta_over_vol", "beta_x_vol"):
            _bov_note = (" Beta/Vol ranks β÷vol (high β per unit of risk)." if mom_metric == "beta_over_vol"
                         else " Beta×Vol ranks β×vol (combined exposure + risk)." if mom_metric == "beta_x_vol"
                         else "")
            st.info(
                f"**Beta selection** (base-day prepended → includes window-start return):{_bov_note}\n\n"
                "• **Bottom-N** → N stocks with **lowest score** per leg (most defensive) "
                "→ common → K smallest mean-score bought\n\n"
                "• **Top-N** → N stocks with **highest score** per leg (most aggressive) "
                "→ common → K largest mean-score bought",
                icon="ℹ️")

        # Std Dev / Downside Vol info box
        if mom_metric == "sd_over_dv":
            st.info(
                "**Std Dev / Downside Vol ratio** (σ ÷ DV):\n\n"
                "Computes Standard Deviation Volatility ÷ Downside Volatility per leg for each stock.\n\n"
                "• **Top-N** → N stocks with **highest ratio** per leg → common → K largest mean-ratio bought\n\n"
                "• **Bottom-N** → N stocks with **lowest ratio** per leg → common → K smallest mean-ratio bought\n\n"
                "No High/Low vol direction — ranking is purely by the σ÷DV ratio.",
                icon="📊")

        if mom_metric not in ("off",):
            _mside_lbl = st.radio(
                "Selection side", ["Top-N (best) & common", "Bottom-N (worst) & common"],
                horizontal=True, key="side_mom",
                help="Top-N picks the best stocks per leg and intersects; "
                     "Bottom-N picks the worst (laggard basket).")
            mom_selection_side = "top" if _mside_lbl.startswith("Top") else "bottom"
        else:
            mom_selection_side = "top"

        st.divider()

        # ── Enable Fall Entry & Exit ──────────────────────────────────────────
        st.caption("**Selection Window**")
        mom_use_fixed_fall = st.checkbox(
            "Enable Fall Entry & Exit",
            value=False, key="mom_fixed_fall",
            help="When ON: rankings use TWO trailing windows anchored to the previous "
                 "cycle's 10%+ fall dates.\n"
                 "• Fall Entry window: last N days ending at the prev PEAK date\n"
                 "• Fall Exit  window: last N days ending at the prev TROUGH date\n"
                 "Top-N stocks per window → intersection → Top-K bought.\n"
                 "Cycle 1 is skipped (no prior fall). Buy date = prev sell date.\n"
                 "When OFF: use last two scheduled legs (auto rise/fall detection).")

        if mom_use_fixed_fall:
            st.caption("ℹ️ Two windows anchored to the **previous cycle's fall** "
                       "(peak & trough dates). Configure the lookback below.")
            _fe_col, _fx_col = st.columns(2)
            with _fe_col:
                mom_fall_entry_days = int(st.number_input(
                    "Fall Entry Days", min_value=5, max_value=3650, value=100, step=1,
                    key="mom_fe_days",
                    help="Trailing trading-day lookback ending at the prev cycle's PEAK date "
                         "(start of the fall). e.g. 100 = last 100 Aux2=1 closes before the peak."))
            with _fx_col:
                mom_fall_exit_days = int(st.number_input(
                    "Fall Exit Days", min_value=5, max_value=3650, value=100, step=1,
                    key="mom_fx_days",
                    help="Trailing trading-day lookback ending at the prev cycle's TROUGH date "
                         "(end of the fall). e.g. 100 = last 100 Aux2=1 closes before the trough."))
            st.caption(f"Fall Entry: {mom_fall_entry_days}d ending at prev **peak** · "
                       f"Fall Exit: {mom_fall_exit_days}d ending at prev **trough**")
        else:
            mom_fall_entry_days = 100
            mom_fall_exit_days  = 100
            st.caption("Auto: last two scheduled legs (Rise + Fall, or Rise + dynamic fall window).")

        st.divider()

        # ── Stock Selection (unified Top N) ───────────────────────────────────
        if mom_metric == "off":
            st.caption("**Volatility Selection (no ROC)**")
            _dir = st.radio("Filter direction",
                            ["Low volatility (calmest)", "High volatility (most volatile)"],
                            horizontal=True, key="mom_vf_dir_off")
            mom_vol_filter = "low" if _dir.startswith("Low") else "high"
            mom_vol_dir = mom_vol_filter
            mom_top_n = int(st.number_input(
                "Top N per window", min_value=1, max_value=2000, value=50, step=1,
                key="mom_topn_off",
                help="Top-N stocks per window. Common of both windows = candidate pool."))
            mom_vol_days_off = int(st.number_input(
                "Trailing days (volatility window)", min_value=5, max_value=3650,
                value=100, step=1, key="mom_vol_days_off",
                help="Trailing trading days for each reference date."))
            mom_top_k = int(st.number_input(
                "Common Stocks to Buy", min_value=1, max_value=100, value=10, step=1,
                key="mom_k_off"))
            st.caption(f"top-{mom_top_n} per {mom_vol_days_off}d window → intersection → buy {mom_top_k}")
            mom_vol_filter_n = mom_top_n
            mom_vf_windows = [("fall_entry", mom_vol_days_off), ("fall_exit", mom_vol_days_off)]
            mom_vol_filter_lookback = mom_vol_days_off
        else:
            st.caption("**Stock Selection**")
            mom_top_n = int(st.number_input(
                "Top N (Rise & Fall legs)", min_value=1, max_value=2000, value=50, step=1,
                key="mom_top_n",
                help="Single Top-N applied to BOTH Rise and Fall legs (and fixed Fall Entry/Exit "
                     "windows when enabled). Stocks common across legs → final K bought."))
            mom_top_k = int(st.number_input(
                "Common Stocks to Buy (K)", min_value=1, max_value=100, value=10, step=1,
                key="mom_k",
                help="Final basket size — top-K from the common set."))

        st.divider()

        st.caption("**NIFTY Cycle Thresholds**")
        mom_nifty_pct = st.slider("NIFTY rise % (BUY trigger & SELL recovery)",
                                  0.5, 20.0, 5.0, 0.5, key="mom_nifty_pct")
        mom_fall = st.slider("Fall: % drop from running peak", 1.0, 40.0, 10.0, 0.5,
                             key="mom_fall")
        mom_max_hold = st.slider("Keep-holding window (years, no-fall)", 0.5, 5.0, 2.0, 0.5,
                                 key="mom_hold")
        mom_exact_trigger = st.checkbox(
            "Exact Trigger Mode",
            value=False,
            key="mom_exact_trigger",
            help=(
                "**Exact Trigger Mode** separates SELL and BUY into two distinct dates:\n\n"
                f"• **SELL** exactly when NIFTY drops n% from its running peak (fall confirm date)\n\n"
                f"• **BUY** again only when NIFTY recovers n% from the trough (recovery date)\n\n"
                "In the default mode, sell and the next buy happen on the same date (recovery). "
                "In Exact Trigger Mode, you exit at the exact fall and re-enter at the exact recovery — "
                "buy and sell dates are always different."
            ),
        )
        st.divider()

        # ── Aux1 Selection Mode ───────────────────────────────────────────────
        st.caption("**Aux1 Selection Mode**")
        mom_use_aux1 = st.checkbox(
            "Enable Aux1 Selection",
            value=False, key="mom_use_aux1",
            help=(
                "When ON: stocks are selected from Aux1=1 stocks on the buy date.\n"
                "Selection pool = Aux1=1 (instead of Aux2=1). ~30 stocks typically qualify.\n"
                "Stocks with Aux1=1 are bought even if Aux2=0 on buy date.\n"
                "Quartile ranking still uses the Aux2=1 universe.\n"
                "Bought stocks show which quartile they fall in among Aux2=1 stocks.\n"
                "When OFF: default — Aux2=1 required on buy date."
            ),
        )
        if mom_use_aux1:
            st.caption("ℹ️ Selection from **Aux1=1** stocks · Exit when Aux1=0 · Quartile ranking uses **Aux2=1** universe")

        st.divider()

        # ── Fixed Hold Period ─────────────────────────────────────────────────
        st.caption("**Fixed Hold Period**")
        mom_use_fixed_hold = st.checkbox(
            "Enable Fixed Hold Period",
            value=False, key="mom_fixed_hold",
            help=(
                "When ON: each trade is held for a fixed number of calendar days "
                "(30 / 60 / 90) instead of waiting for a NIFTY fall trigger.\n\n"
                "• The 10% fall exit is disabled in this mode.\n"
                "• NIFTY rise trigger still used for the BUY date.\n"
                "• If Aux1 Selection is also ON: exit at the earlier of "
                "(first Aux1=0 date) or (buy date + N days).\n"
                "• After each fixed hold, the system searches for the next "
                "NIFTY rise trigger to start a new cycle."
            ),
        )
        if mom_use_fixed_hold:
            mom_fixed_hold_days = st.selectbox(
                "Hold period (calendar days)",
                options=[30, 60, 90],
                index=0, key="mom_hold_days",
                help="Exit the trade after this many calendar days from the buy date "
                     "(or earlier if Aux1 drops to 0).",
            )
            st.caption(f"ℹ️ Exit after **{mom_fixed_hold_days} days** · No NIFTY fall exit")
        else:
            mom_fixed_hold_days = 30   # default, not used when disabled

        st.divider()

        st.caption("**Portfolio**")
        mc_a, mc_b = st.columns(2)
        with mc_a:
            mom_capital = st.number_input("Initial Capital (₹)", 10_000, value=100_000,
                                          step=5_000, key="mom_cap")
        with mc_b:
            mom_reinvest = st.checkbox("Reinvest profits", value=True, key="mom_re")
        st.divider()

        mom_run_btn = st.button("🚀 Run Momentum Analysis", type="primary",
                                use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# NO FILES — welcome screen
# ══════════════════════════════════════════════════════════════════════════════

if not dates_file or not data_file:
    st.markdown('<div class="logo-text" style="text-align:center;padding:40px 0 10px">S³</div>', unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center;color:#8B9DB5'>Multi-Leg Stock Selection System</h3>",
                unsafe_allow_html=True)
    st.markdown("""
    <div style='max-width:680px;margin:0 auto;text-align:left'>
    <div class='card'>
    <b>How It Works</b><br><br>
    1. Upload <code>Dates.xlsx</code> (phase schedule + NIFTY daily closes)<br>
    2. Upload <code>Data.xlsx</code> (stock universe — one sheet per ticker)<br>
    3. Configure the multi-leg pattern in the sidebar<br>
    4. Set NIFTY entry/exit thresholds<br>
    5. Click <b>Run Analysis</b>
    </div>
    <div class='card' style='margin-top:12px'>
    <b>NIFTY Threshold Logic</b><br><br>
    • <b>Entry:</b> After the pattern window, wait until NIFTY rises by N% from phase start → BUY<br>
    • <b>Exit:</b> During the following sell phase, wait until NIFTY falls by M% → SELL<br>
    • If threshold never hit → fallback to phase start (entry) or phase end (exit)
    </div>
    <div class='card' style='margin-top:12px'>
    <b>New: Reshuffle Threshold &amp; Three-Leg Selection</b><br><br>
    • <b>Reshuffle (optional):</b> if NIFTY falls more than your chosen % (e.g. -10%) during a
      Fall leg, that window is skipped ('reshuffled') and the reason is recorded.<br>
    • <b>Three-leg common stocks:</b> trading candidates are the common stocks across the
      pattern legs <i>and</i> the entry segment (Fall exit → NIFTY entry-trigger), computed
      <b>per window</b> — so each window has its own stock set.
    </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════


# ── Cache file bytes in session_state to avoid re-reading on every rerun ──────
def _get_bytes(key, uploader):
    if key not in st.session_state or st.session_state.get(f"{key}_name") != uploader.name:
        st.session_state[key] = uploader.read()
        st.session_state[f"{key}_name"] = uploader.name
    return st.session_state[key]

dates_bytes = _get_bytes("dates_bytes", dates_file)
data_bytes  = _get_bytes("data_bytes",  data_file)

with st.spinner("🔍 Validating files..."):
    val = validate_files(dates_bytes, data_bytes)

if val["errors"]:
    for e in val["errors"]:
        st.error(f"❌ {e}")
    st.stop()

with st.spinner("📅 Loading phase schedule..."):
    phases = load_phases(dates_bytes)
with st.spinner("📈 Loading NIFTY data..."):
    nifty_df = load_nifty(dates_bytes)
with st.spinner("🏢 Loading stock universe (cached after first load)..."):
    stock_dict = load_all_stocks(data_bytes)

# ── Data validation banner ────────────────────────────────────────────────────
st.markdown("""
<div style='background:rgba(108,99,255,0.06);border:1px solid rgba(108,99,255,0.2);
     border-radius:10px;padding:10px 16px;margin-bottom:8px'>
<span style='font-size:0.75rem;color:#8B9DB5;font-weight:600;letter-spacing:0.05em'>
✅ DATA LOADED SUCCESSFULLY
</span>
</div>""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("📅 Total Phases",       val["n_phases"],   help="Number of Rise/Fall market phases loaded from Dates.xlsx")
c2.metric("📈 NIFTY Data Rows",    val["nifty_rows"], help="Daily NIFTY close prices available for analysis")
c3.metric("🏢 Stocks in Universe", val["n_stocks"],   help="Number of individual stock sheets loaded from Data.xlsx")
c4.metric("📊 Date Range", val.get("date_range", "—").replace(" → ", " → ") if val.get("date_range") else "—",
          help="Full date range covered by the phase schedule")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE PHASE RETURNS (cached)
# ══════════════════════════════════════════════════════════════════════════════

with st.spinner("Computing phase returns..."):
    # ── Feature A: optional low-volatility filter (runs BEFORE top-N) ─────────
    _excluded_lowvol = ()
    if 'lowvol_on' in dir() and lowvol_on:
        _vols = {}
        for _tkr, _sdf in stock_dict.items():
            try:
                _dr = _sdf["close"].pct_change().dropna()
            except Exception:
                continue
            if len(_dr) > 1:
                _vols[_tkr] = float(_dr.std())
        if _vols:
            _keep = {t for t, _ in sorted(_vols.items(), key=lambda kv: kv[1])[:int(lowvol_n)]}
            _excluded_lowvol = tuple(t for t in _vols if t not in _keep)
        _n_before = len(stock_dict)
        _n_after = _n_before - len(_excluded_lowvol)
        st.info(f"Low-vol filter: universe reduced from {_n_before} → {_n_after} stocks "
                f"(keeping the {lowvol_n} calmest by daily volatility)")

    returns_df = compute_all_phase_returns(
        stock_dict, phases, nifty_df, excluded_tickers=_excluded_lowvol
    )

if returns_df.empty:
    st.error("No phase returns could be computed. Check your data files.")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# MOMENTUM BASED INVESTMENT  —  self-contained branch (stops before short-term)
# ══════════════════════════════════════════════════════════════════════════════

if strategy_mode == "Momentum Based Investment":
    m_tab_overview, m_tab_cycles, m_tab_invest, m_tab_vis, m_tab_export = st.tabs([
        "📋 Overview", "🔁 Cycles & Trades", "💰 Investment Analysis",
        "📈 NIFTY Cycle View", "⬇️ Export",
    ])

    # ── Overview (always available) ───────────────────────────────────────────
    with m_tab_overview:
        _section("Momentum Strategy — How This Run Works")
        _beta_side_lbl = "lowest β (defensive)" if mom_selection_side == "bottom" else "highest β (aggressive)"
        _metric_display = {
            "roc": "ROC", "vol": f"Volatility ({mom_vol_dir})",
            "volxroc": "ROC×Vol", "both": f"Both — ROC ∩ Volatility ({mom_vol_dir})",
            "roc_over_vol": "ROC / Volatility", "off": "Off (volatility filter only)",
            "beta": f"Beta (NIFTY ln-ret, base-day prepended) — {_beta_side_lbl}",
            "beta_over_vol": f"Beta / Volatility — {_beta_side_lbl}",
            "beta_x_vol": f"Beta × Volatility — {_beta_side_lbl}",
            "sd_over_dv": "Std Dev / Downside Vol (σ÷DV ratio)",
        }.get(mom_metric, mom_metric)
        _vol_type_display = "Downside" if mom_vol_type == "downside" else "Standard"
        if mom_metric == "off":
            _card(
                f"<b>Selection (Off — pure volatility):</b> top-<b>{mom_top_n}</b> "
                f"{'calmest' if mom_vol_filter=='low' else 'most-volatile'} stocks per "
                f"<b>{mom_vol_days_off}-day</b> window ({_vol_type_display} vol) at fall entry & exit → "
                f"intersection → buy <b>{mom_top_k}</b>. No leg ranking.<br>"
                f"<b>Buy</b> +{mom_nifty_pct:g}% · <b>Fall</b> −{mom_fall:g}% · "
                f"<b>Hold max</b> {mom_max_hold:g}yr"
            )
        else:
            _win_desc = (f"Fall Entry {mom_fall_entry_days}d@prev-peak + "
                          f"Fall Exit {mom_fall_exit_days}d@prev-trough"
                         if mom_use_fixed_fall
                         else "Last two scheduled legs (auto rise/fall detection)")
            _aux1_badge = (" &nbsp;·&nbsp; <b style='color:#00C896'>⬆ Aux1 ON</b> (exit on Aux1=0)"
                           if mom_use_aux1 else "")
            _hold_badge = (f" &nbsp;·&nbsp; <b style='color:#FFD700'>⏱ Fixed Hold {mom_fixed_hold_days}d</b> (no NIFTY fall exit)"
                           if mom_use_fixed_hold else "")
            _exit_line  = ("" if mom_use_fixed_hold
                           else f" · <b>Fall</b> −{mom_fall:g}% · <b>Hold max</b> {mom_max_hold:g}yr")
            _card(
                f"<b>Window:</b> {_win_desc} &nbsp;·&nbsp; "
                f"<b>Rank by:</b> {_metric_display} &nbsp;·&nbsp; "
                f"<b>Vol type:</b> {_vol_type_display} &nbsp;·&nbsp; "
                f"<b>Top-N:</b> {mom_top_n} &nbsp;·&nbsp; <b>K:</b> {mom_top_k}"
                f"{_aux1_badge}{_hold_badge}<br>"
                f"<b>Buy</b> +{mom_nifty_pct:g}%{_exit_line}"
            )

        _section("Phase Schedule")
        _phase_disp = phases.copy()
        _phase_disp["entry_date"] = _phase_disp["entry_date"].dt.strftime("%d-%b-%Y")
        _phase_disp["exit_date"]  = _phase_disp["exit_date"].dt.strftime("%d-%b-%Y")

        def _hl_trade_m(s):
            return ["background-color:#C6EFCE;color:#1A6B3C" if v == "Rise"
                    else "background-color:#FFC7CE;color:#9C0006" if v == "Fall"
                    else "" for v in s]
        st.dataframe(_phase_disp.style.apply(_hl_trade_m, subset=["trade"]),
                     use_container_width=True, height=300)

    # ── Run the momentum engine (button or cached) ────────────────────────────
    mom_run_local = "mom_run_btn" in locals() and mom_run_btn
    if mom_run_local or "mom_results" in st.session_state:
        if mom_run_local:
            with st.spinner("Running momentum analysis..."):
                _mres = run_momentum(
                    nifty_df=nifty_df, stock_dict=stock_dict, returns_df=returns_df,
                    phases=phases, pattern=mom_pattern,
                    metric=mom_metric, vol_direction=mom_vol_dir,
                    vol_type=mom_vol_type,
                    top_n=int(mom_top_n),
                    top_k_common=int(mom_top_k),
                    nifty_pct=float(mom_nifty_pct), fall_pct=float(mom_fall),
                    leg_count=int(mom_leg_count),
                    max_hold_years=float(mom_max_hold),
                    vol_pct=int(mom_vol_pct),
                    selection_side=mom_selection_side,
                    vol_filter=mom_vol_filter,
                    vol_filter_n=int(mom_vol_filter_n),
                    vf_windows=mom_vf_windows,
                    vol_filter_lookback_days=int(mom_vol_filter_lookback),
                    use_fixed_fall=bool(mom_use_fixed_fall),
                    fall_entry_days=int(mom_fall_entry_days),
                    fall_exit_days=int(mom_fall_exit_days),
                    exact_trigger_mode=bool(mom_exact_trigger),
                    use_aux1_selection=bool(mom_use_aux1),
                    use_fixed_hold=bool(mom_use_fixed_hold),
                    fixed_hold_days=int(mom_fixed_hold_days),
                )
            st.session_state["mom_results"] = _mres
            st.session_state["mom_cfg"] = {
                "pattern": mom_pattern, "metric": mom_metric, "vol_dir": mom_vol_dir,
                "vol_type": mom_vol_type,
                "top_n": int(mom_top_n),
                "top_k": int(mom_top_k), "nifty_pct": float(mom_nifty_pct),
                "fall": float(mom_fall), "leg_count": int(mom_leg_count),
                "max_hold": float(mom_max_hold),
                "vol_pct": int(mom_vol_pct),
                "selection_side": mom_selection_side,
                "vol_filter": mom_vol_filter,
                "vol_filter_n": int(mom_vol_filter_n),
                "vf_windows": mom_vf_windows,
                "vol_filter_lookback_days": int(mom_vol_filter_lookback),
                "use_fixed_fall": bool(mom_use_fixed_fall),
                "fall_entry_days": int(mom_fall_entry_days),
                "fall_exit_days": int(mom_fall_exit_days),
                "exact_trigger_mode": bool(mom_exact_trigger),
                "use_aux1_selection": bool(mom_use_aux1),
                "use_fixed_hold": bool(mom_use_fixed_hold),
                "fixed_hold_days": int(mom_fixed_hold_days),
                "capital": float(mom_capital), "reinvest": bool(mom_reinvest),
            }

        _mres = st.session_state["mom_results"]
        _mcfg = st.session_state.get("mom_cfg", {})
        m_per_trade = _mres["per_trade_df"]
        m_cycle     = _mres["cycle_df"]
        m_cands     = _mres["candidates_df"]
        m_status    = _mres["status_df"]
        m_elig      = _mres.get("eligible_ranks_df", pd.DataFrame())
        m_legrank   = _mres.get("leg_rank_df", pd.DataFrame())
        m_audit     = _mres.get("audit_df", pd.DataFrame())
        m_vol_audit = _mres.get("vol_audit_df", pd.DataFrame())
        _m_cap      = float(_mcfg.get("capital", 100_000))
        _m_re       = bool(_mcfg.get("reinvest", True))

        # ── Cycles & Trades ────────────────────────────────────────────────────
        with m_tab_cycles:
            if m_cycle.empty:
                st.warning("No cycles were generated. Check the status table below — "
                           "the buy trigger or common-stock conditions may not have been met.")
            else:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Completed / Total Cycles",
                          f"{int((m_cycle['status']=='Completed cycle').sum())} / {len(m_cycle)}")
                k2.metric("Total Trades", int(len(m_per_trade)))
                _avg = m_per_trade["return_pct"].mean() if not m_per_trade.empty else 0
                k3.metric("Avg Trade Return", f"{_avg:+.2f}%", delta_color=_color(_avg))
                _wr = (m_per_trade["return_pct"] > 0).mean()*100 if not m_per_trade.empty else 0
                k4.metric("Win Rate", f"{_wr:.1f}%")

                _section("Cycle Ledger (buy → peak → fall → recovery → sell)")
                cyc = m_cycle.copy()
                for dc in ["buy_trigger_date", "peak_date", "fall_confirm_date",
                           "sell_date"]:
                    if dc in cyc.columns:
                        cyc[dc] = pd.to_datetime(cyc[dc], errors="coerce").dt.strftime("%d-%b-%Y")
                show_cols = [c for c in ["cycle", "source_window", "buy_trigger_date",
                             "nifty_at_buy", "peak_close", "peak_date", "fall_confirm_date",
                             "trough_close", "sell_date", "nifty_at_sell", "n_stocks",
                             "avg_return_pct", "held_days", "status"] if c in cyc.columns]
                disp = cyc[show_cols].rename(columns=lambda c: c.replace("_", " ").title())

                def _hl_cyc(row):
                    try:
                        v = float(row.get("Avg Return Pct", 0))
                    except Exception:
                        v = 0
                    col = "#C6EFCE" if v > 0 else "#FFC7CE" if v < 0 else ""
                    fg  = "#1A6B3C" if v > 0 else "#9C0006" if v < 0 else ""
                    return [f"background-color:{col};color:{fg}" if c == "Avg Return Pct" else ""
                            for c in row.index]
                st.dataframe(disp.style.apply(_hl_cyc, axis=1)
                             .format({"Avg Return Pct": "{:+.2f}"}, na_rep="—"),
                             use_container_width=True, height=320, hide_index=True)

                # Cycle inspector
                _section("Inspect a Cycle — common stocks & per-stock trades")
                cyc_labels = [f"Cycle {int(r['cycle'])}  (window {int(r['source_window'])} · "
                              f"{pd.Timestamp(r['buy_trigger_date']).strftime('%d-%b-%Y')} → "
                              f"{pd.Timestamp(r['sell_date']).strftime('%d-%b-%Y')})"
                              for _, r in m_cycle.iterrows()]
                sel_cyc = st.selectbox("Cycle", cyc_labels, key="mom_cyc_sel")
                sel_cyc_no = int(m_cycle.iloc[cyc_labels.index(sel_cyc)]["cycle"])

                _crow = m_cycle[m_cycle["cycle"] == sel_cyc_no]
                _fun = (str(_crow.iloc[0].get("selection_funnel", "")) if not _crow.empty else "")
                if _fun:
                    st.caption(f"**Selection funnel:** {_fun}")

                if not m_cands.empty:
                    cd = m_cands[m_cands["cycle"] == sel_cyc_no].copy()
                    if not cd.empty:
                        lead = [c for c in ["common_rank", "beta_rank", "ticker",
                                "mean_roc", "mean_vol", "mean_beta_nifty", "mean_corr_nifty",
                                "selected_to_buy", "traded"] if c in cd.columns]
                        legc = [c for c in cd.columns if "|" in c]
                        cshow = cd[lead + legc].sort_values("common_rank")
                        cshow = cshow.rename(columns=lambda c: c.replace("_", " ").title())

                        def _hl_buy_m(row):
                            return (["background-color:#C6EFCE;color:#1A6B3C"] * len(row)
                                    if str(row.get("Selected To Buy")) == "True" else [""] * len(row))
                        st.markdown("**Common stocks ranked for this cycle** (highlighted = bought)")
                        st.dataframe(cshow.style.apply(_hl_buy_m, axis=1),
                                     use_container_width=True, height=300, hide_index=True)

                if not m_per_trade.empty:
                    tt = m_per_trade[m_per_trade["cycle"] == sel_cyc_no].copy()
                    if not tt.empty:
                        for dc in ["entry_date", "exit_date"]:
                            tt[dc] = pd.to_datetime(tt[dc], errors="coerce").dt.strftime("%d-%b-%Y")
                        cols = [c for c in ["ticker", "entry_date", "entry_price",
                                "exit_date", "exit_price", "return_pct", "nifty_return",
                                "alpha", "days_held"] if c in tt.columns]
                        tshow = tt[cols].rename(columns=lambda c: c.replace("_", " ").title())
                        st.markdown("**Per-stock trades for this cycle**")
                        st.dataframe(
                            tshow.style.format({"Return Pct": "{:+.2f}", "Alpha": "{:+.2f}",
                                                "Nifty Return": "{:+.2f}", "Entry Price": "{:.2f}",
                                                "Exit Price": "{:.2f}"}, na_rep="—"),
                            use_container_width=True, height=320, hide_index=True)

                # ── Verification: ALL eligible stocks ranked (quartiles) ────────
                if not m_elig.empty:
                    ev = m_elig[m_elig["cycle"] == sel_cyc_no].copy()
                    if not ev.empty:
                        for dc in ["entry_date", "exit_date"]:
                            ev[dc] = pd.to_datetime(ev[dc], errors="coerce").dt.strftime("%d-%b-%Y")
                        ev["Traded?"] = ev["traded"].map(lambda v: "✓" if bool(v) else "")
                        if "in_aux1" in ev.columns:
                            ev["InAux1"] = ev["in_aux1"].map(lambda v: "Y" if v is True or v==1 else ("N" if v is False or v==0 else "—"))
                        if "in_aux2" in ev.columns:
                            ev["InAux2"] = ev["in_aux2"].map(lambda v: "Y" if bool(v) else "N")
                        ecols = [c for c in ["rank", "ticker", "quartile", "InAux1", "InAux2",
                                 "entry_date", "exit_date", "entry_price", "exit_price", "return_pct",
                                 "nifty_return", "alpha", "Traded?"] if c in ev.columns]
                        eshow = ev[ecols].sort_values("rank")
                        eshow = eshow.rename(columns=lambda c: c.replace("_", " ").title()
                                             if c not in ("Traded?", "InAux1", "InAux2") else c)
                        n_tr_e = int(ev["traded"].sum())
                        _aux1_note = " · Aux1 Selection ON (pool=Aux1=1; quartile=Aux2=1)" if _mcfg.get("use_aux1_selection") else ""
                        st.markdown(f"**Eligible Stock Ranking — verification{_aux1_note}** "
                                    f"({len(ev)} eligible · {n_tr_e} bought/sold, highlighted)")

                        def _hl_traded_e(row):
                            return (["background-color:#C6EFCE;color:#1A6B3C;font-weight:600"] * len(row)
                                    if str(row.get("Traded?")) == "✓" else [""] * len(row))
                        st.dataframe(
                            eshow.style.apply(_hl_traded_e, axis=1)
                                 .format({"Return Pct": "{:+.2f}", "Alpha": "{:+.2f}",
                                          "Nifty Return": "{:+.2f}", "Entry Price": "{:.2f}",
                                          "Exit Price": "{:.2f}"}, na_rep="—"),
                            use_container_width=True, height=380, hide_index=True)

                _section("Full Trade Log")
                full = m_per_trade.copy()
                for dc in ["entry_date", "exit_date", "buy_trigger_date", "sell_date_cycle"]:
                    if dc in full.columns:
                        full[dc] = pd.to_datetime(full[dc], errors="coerce").dt.strftime("%d-%b-%Y")
                fcols = [c for c in ["cycle", "source_window", "ticker", "buy_trigger_date",
                         "entry_date", "entry_price", "sell_date_cycle", "exit_date",
                         "exit_price", "return_pct", "nifty_return", "alpha", "days_held",
                         "status"] if c in full.columns]
                st.dataframe(full[fcols].rename(columns=lambda c: c.replace("_", " ").title()),
                             use_container_width=True, height=400, hide_index=True)

            # Status table (skipped windows etc.)
            if not m_status.empty:
                with st.expander("ℹ️ Window-by-window status (incl. skipped windows)", expanded=False):
                    sd = m_status.copy()
                    for dc in ["pattern_start", "pattern_end", "buy_trigger_date", "sell_date"]:
                        if dc in sd.columns:
                            sd[dc] = pd.to_datetime(sd[dc], errors="coerce").dt.strftime("%d-%b-%Y")
                    st.dataframe(sd.rename(columns=lambda c: c.replace("_", " ").title()),
                                 use_container_width=True, height=360, hide_index=True)

        # ── Investment Analysis (reuses the shared module) ──────────────────────
        with m_tab_invest:
            if m_per_trade.empty or m_per_trade["window_idx"].nunique() < 2:
                st.warning("Need at least 2 completed cycles for investment analysis.")
            else:
                _ia = compute_investment_analysis(
                    m_per_trade, initial_capital=_m_cap,
                    alloc_mode="equal", reinvest=_m_re)
                if _ia is None:
                    st.warning("Not enough cycles to compute investment analysis.")
                else:
                    m = _ia["metrics"]
                    _section(f"💰 Investment Analysis — {fmt_inr_full(_m_cap)} Initial Capital")
                    r1 = st.columns(4)
                    r1[0].metric("Final Equity", fmt_inr_full(m["final_equity"]))
                    r1[1].metric("Total P/L", fmt_inr_full(m["total_pl"]),
                                 delta=f"{m['total_pl_pct']:+.1f}%")
                    r1[2].metric("CAGR", "N/A" if np.isnan(m["cagr"]) else f"{m['cagr']:+.2f}%")
                    r1[3].metric("Max Drawdown", f"{m['mdd_pct']:.1f}%", delta_color="inverse")
                    r2 = st.columns(4)
                    r2[0].metric("CAR / MDD", "N/A" if np.isnan(m["calmar"]) else f"{m['calmar']:.2f}")
                    r2[1].metric("Sharpe", "N/A" if np.isnan(m["sharpe"]) else f"{m['sharpe']:.2f}")
                    r2[2].metric("Win Rate", f"{m['win_rate']:.1f}%")
                    r2[3].metric("Avg Holding Days",
                                 "N/A" if np.isnan(m["avg_holding_days"]) else f"{m['avg_holding_days']:.0f}")

                    eq = _ia["equity_curve"].dropna(subset=["exit_date"]).sort_values("exit_date")
                    if not eq.empty:
                        up = float(eq["equity_inr"].iloc[-1]) >= _m_cap
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=eq["exit_date"], y=eq["equity_inr"], mode="lines+markers",
                            line=dict(color="#00C896" if up else "#FF4B6E", width=2.5),
                            marker=dict(size=6), name="Equity (₹)"))
                        fig.add_hline(y=_m_cap, line_dash="dash", line_color="#8B9DB5")
                        fig.update_layout(height=340, margin=dict(t=20, b=20, l=10, r=10),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font_color="#C9C9C9", title="Equity Curve (sell date of each cycle)",
                            xaxis_title="Cycle sell date", yaxis_title="Equity (₹)",
                            xaxis=dict(color="#8B9DB5"), yaxis=dict(color="#8B9DB5", gridcolor="#2A2A4A"),
                            title_font=dict(color="#C9C9C9", size=14))
                        st.plotly_chart(fig, use_container_width=True)

                    yw = _ia["yearwise"]
                    if not yw.empty:
                        _section("Year-wise Breakdown")
                        d = yw.copy()
                        d["Invested(₹)"] = d["Invested"].map(fmt_inr_full)
                        d["Profit(₹)"]   = d["Profit"].map(fmt_inr_full)
                        d["Equity(₹)"]   = d["Cumulative Equity"].map(fmt_inr_full)
                        d["Return%"]     = d["Return%"].map(lambda v: f"{v:+.2f}%" if pd.notna(v) else "—")
                        d["Win Rate"]    = d["Win Rate"].map(lambda v: f"{v:.1f}%" if pd.notna(v) else "—")
                        d["Year"]        = d["Year"].astype(str)
                        st.dataframe(d[["Year", "Windows", "Trades", "Invested(₹)", "Profit(₹)",
                                        "Return%", "Win Rate", "Equity(₹)"]],
                                     use_container_width=True, hide_index=True)

        # ── NIFTY Cycle View ────────────────────────────────────────────────────
        with m_tab_vis:
            if m_cycle.empty:
                st.warning("Run the momentum analysis to see cycle charts.")
            else:
                _section("NIFTY Path — Buy → Peak → Fall → Sell")
                _card("The chart shows NIFTY across one cycle. "
                      "<span style='color:#00C896'><b>▲ BUY</b></span> on the +rise trigger, "
                      "<span style='color:#FFD700'><b>★ PEAK</b></span> the running high, "
                      "<span style='color:#FF4B6E'><b>● FALL</b></span> where the drop is confirmed, "
                      "<span style='color:#FF4B6E'><b>▼ SELL</b></span> on the recovery.")
                cyc_labels2 = [f"Cycle {int(r['cycle'])}  ({pd.Timestamp(r['buy_trigger_date']).strftime('%d-%b-%Y')} → "
                               f"{pd.Timestamp(r['sell_date']).strftime('%d-%b-%Y')})"
                               for _, r in m_cycle.iterrows()]
                sel2 = st.selectbox("Cycle", cyc_labels2, key="mom_vis_sel")
                row = m_cycle.iloc[cyc_labels2.index(sel2)]
                b_d = pd.Timestamp(row["buy_trigger_date"]); s_d = pd.Timestamp(row["sell_date"])
                seg = nifty_df[(nifty_df.index >= b_d - pd.Timedelta(days=10)) &
                               (nifty_df.index <= s_d + pd.Timedelta(days=10))]
                if not seg.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=seg.index, y=seg["close"], mode="lines",
                                  line=dict(color="#6C63FF", width=2), name="NIFTY"))

                    def _mark(dt, label, color, sym, pos):
                        if dt is None or pd.isna(dt):
                            return
                        dt = pd.Timestamp(dt)
                        rr = seg[seg.index >= dt]
                        if rr.empty:
                            rr = seg[seg.index <= dt]
                        if rr.empty:
                            return
                        y = float(rr["close"].iloc[0])
                        fig.add_trace(go.Scatter(x=[dt], y=[y], mode="markers+text",
                            marker=dict(size=14, color=color, symbol=sym,
                                        line=dict(color="#fff", width=1.5)),
                            text=[label], textposition=pos,
                            textfont=dict(color=color, size=11, family="Arial Black"),
                            name=label))
                    _mark(row.get("buy_trigger_date"), "BUY", "#00C896", "triangle-up", "top center")
                    _mark(row.get("peak_date"), "PEAK", "#FFD700", "star", "top center")
                    _mark(row.get("fall_confirm_date"), "FALL", "#FF4B6E", "circle", "bottom center")
                    _mark(row.get("sell_date"), "SELL", "#FF4B6E", "triangle-down", "bottom center")
                    if pd.notna(row.get("peak_close")):
                        lvl = float(row["peak_close"]) * (1 - _mcfg.get("fall", 10)/100)
                        fig.add_hline(y=lvl, line_dash="dash", line_color="#FF4B6E",
                                      annotation_text=f"Peak −{_mcfg.get('fall',10):g}%",
                                      annotation_font=dict(color="#FF4B6E"))
                    fig.update_layout(height=460, margin=dict(t=30, b=20, l=20, r=20),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#C9C9C9", xaxis=dict(color="#8B9DB5", gridcolor="#2A2A4A"),
                        yaxis=dict(color="#8B9DB5", gridcolor="#2A2A4A"),
                        legend=dict(font=dict(color="#C9C9C9"), orientation="h", y=1.1),
                        hovermode="x unified")
                    st.plotly_chart(fig, use_container_width=True)

        # ── Export ───────────────────────────────────────────────────────────────
        with m_tab_export:
            _section("Download Momentum Report (single interactive workbook)")
            _card("One workbook with a <b>Dashboard</b> — type a cycle number in one cell and "
                  "every <b>View</b> sheet (Trades, Eligible Ranking, Candidates, Leg Rankings, "
                  "NIFTY Path, Monthwise) auto-updates to that cycle. Plus the enriched "
                  "<b>Cycle Ledger (all)</b> (per-cycle Q1–Q4, Q3+Q4, Q3+Q4 %, click ▶ to drill "
                  "in), Overall Monthwise, and <b>all</b> the detailed sheets — Portfolio Summary, "
                  "Cycle Status, Candidates, Eligible Stock Ranking, Leg Rankings, Per-Cycle "
                  "Equity, Common Stocks P&L, Trade Log, Stock Summary, NIFTY Cycle Path, "
                  "Yearwise Summary, Phase Schedule, and a per-cycle detail sheet for each cycle. "
                  "(Auto-filtering works in Excel 2007+ / LibreOffice — allow recalculation when prompted.)")
            if not m_per_trade.empty:
                if st.button("Generate Excel File", type="primary", key="mom_xl"):
                    with st.spinner("Building workbook (this is comprehensive — a moment)..."):
                        try:
                            xlb = generate_momentum_interactive_excel(
                                per_trade_df=m_per_trade, cycle_df=m_cycle,
                                candidates_df=m_cands, status_df=m_status,
                                phases=phases, config=_mcfg,
                                eligible_ranks_df=m_elig, leg_rank_df=m_legrank,
                                audit_df=m_audit, vol_audit_df=m_vol_audit,
                                nifty_df=nifty_df, stock_dict=stock_dict,
                                returns_df=returns_df,
                                initial_capital=_m_cap, reinvest=_m_re)
                            # Build descriptive filename from active settings
                            from export.momentum_exporter import _make_run_name as _mrnfn
                            _rn = (_mrnfn(_mcfg)
                                   .replace(" ", "_").replace("/", "ov")
                                   .replace("%", "pct").replace("+",""))
                            _excel_filename = f"{_rn}.xlsx"
                            st.session_state["mom_xl_bytes"]    = xlb
                            st.session_state["mom_xl_filename"] = _excel_filename
                            st.success("✓ Ready! Open the Dashboard and type a cycle number.")
                        except Exception as e:
                            st.error(f"Excel generation failed: {e}")
                if st.session_state.get("mom_xl_bytes"):
                    st.download_button(
                        "⬇️ Download Excel Workbook",
                        data=st.session_state["mom_xl_bytes"],
                        file_name=st.session_state.get("mom_xl_filename", "momentum.xlsx"),
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary")
            else:
                st.info("Run the analysis first to enable export.")
    else:
        for _t in (m_tab_cycles, m_tab_invest, m_tab_vis, m_tab_export):
            with _t:
                st.info("Configure the momentum settings in the sidebar and click "
                        "**🚀 Run Momentum Analysis**.")

    st.stop()
