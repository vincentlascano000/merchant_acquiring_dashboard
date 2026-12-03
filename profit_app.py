"""
Merchant Acquiring – Profitability (separate Streamlit app, own resource limit)
Run: streamlit run profit_app.py      Deploy: same repo, main file path = profit_app.py
Requirements: streamlit>=1.50, pandas, plotly, openpyxl

Economics (per merchant / MID / sub-merchant, actual volumes):
  Gross MDR revenue  = Σ(MDR × volume)
  Interchange        = Σ(interchange rate × volume)
  Net MDR revenue    = Gross MDR revenue − Interchange
  Simulated expense  = volume × expense bps / 10,000
  Contribution       = Net MDR revenue − Simulated expense
  Deposit revenue    = set in section ② B, either directly (bps p.a.) or built up:
                       earning rate × (1 − reserve requirement) − interest paid − other deposit costs
  Deposit offset     = ADB needed = annual MDR shortfall to floor ÷ deposit revenue (bps p.a.)
Sections: ① Profitability Map   ② Floor, Deposits & Repricing (A floor · B deposit revenue · C deposit offset · D repricing)
Data reloads automatically when a repo file is replaced (cache key includes file modified-time + size).
"""
import calendar
import os
import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator as _DG

st.set_page_config(page_title="MA Profitability", layout="wide")

_orig_plotly_chart = _DG.plotly_chart
_CHART_N = [0]


def _plotly_chart_keyed(self, fig, *args, **kwargs):
    if "key" not in kwargs:
        _CHART_N[0] += 1
        kwargs["key"] = f"chart_{_CHART_N[0]}"
    return _orig_plotly_chart(self, fig, *args, **kwargs)


_DG.plotly_chart = _plotly_chart_keyed

SCAN_DIRS = [".", "data", "data/card"]
RR_COLOR = "#E8541E"
CARD_REQUIRED = ["YEAR_MONTH", "PF_DM_TAG", "PF_DM_NAME", "INDUSTRY", "TRXN_CODE", "TOTAL_VOLUME",
                 "TOTAL_COUNT", "MDR", "INTERCHANGE_RATE", "INTERCHANGE_EXPENSE_PHP"]
DATE_COL = "MAX_TRAN_DATE"
SUB_COL = "MERCHANT_NAME_ORIG"
MID_COL = "MID"
SEPS = [",", ";", "\t", "|"]
KEEP_COLS = set(CARD_REQUIRED + [DATE_COL, SUB_COL, "CARD_ACCEPTOR_ID", "MCC"])
AGG_KEYS = ["YEAR_MONTH", "PF_DM_TAG", "PF_DM_NAME", SUB_COL, MID_COL, "INDUSTRY", "MCC", "TRXN_CODE"]
MAIN_APP_URL = ""          # optional: paste the main dashboard URL to show a link back in the sidebar
# ---- deposit revenue defaults (all editable in section ② B)
DEP_DEFAULTS = {"dep_mode": "Enter directly (bps p.a.)", "dep_direct": 300.0,
                "dep_earn": 3.50, "dep_paid": 0.50, "dep_rr": 0.0, "dep_other": 0.0}
QUAD_COLORS = {"① Protect – high volume, above hurdle": "#2E8B57",
               "② Fix – high volume, below hurdle": "#C0392B",
               "③ Grow – low volume, above hurdle": "#2F80ED",
               "④ Review – low volume, below hurdle": "#F2994A"}


# ================================================================ LOADING
def _clean_col(c):
    c = str(c).replace("\ufeff", "").replace("ï»¿", "").strip().strip('"').strip("'").upper()
    return re.sub(r"[^A-Z0-9]+", "_", c).strip("_")


def is_card(cols):
    return set(CARD_REQUIRED) <= {_clean_col(c) for c in cols}


def _header_row(lines):
    for i, ln in enumerate(lines[:15]):
        if "YEAR_MONTH" in {_clean_col(x) for x in re.split(r"[,;\t|]", ln)}:
            return i
    return 0


def _read_any(src, name, nrows=None):
    if str(name).lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(src, header=None, nrows=15)
        skip = next((i for i in range(len(raw))
                     if "YEAR_MONTH" in {_clean_col(x) for x in raw.iloc[i].astype(str)}), 0)
        if hasattr(src, "seek"):
            src.seek(0)
        return pd.read_excel(src, skiprows=skip, nrows=nrows, usecols=lambda c: _clean_col(c) in KEEP_COLS)
    for enc in ("utf-8-sig", "cp1252"):
        try:
            if hasattr(src, "seek"):
                src.seek(0)
                head = src.read(20000)
                src.seek(0)
                head = head.decode(enc) if isinstance(head, bytes) else head
            else:
                with open(src, encoding=enc) as fh:
                    head = fh.read(20000)
            lines = head.splitlines()
            skip = _header_row(lines)
            sep = max(SEPS, key=(lines[skip] if lines else "").count)
            return pd.read_csv(src, encoding=enc, low_memory=False, sep=sep, skiprows=skip, nrows=nrows,
                               usecols=lambda c: _clean_col(c) in KEEP_COLS,
                               dtype={"CARD_ACCEPTOR_ID": str, DATE_COL: str, "MCC": str})
        except UnicodeDecodeError:
            continue
    raise ValueError(f"{name}: could not decode file")


def _norm_ym(s):
    s = s.astype(str).str.strip()
    ok = s.str.match(r"^\d{4}-\d{2}")
    out = s.str[:7].where(ok)
    if (~ok).any():
        out = out.fillna(pd.to_datetime(s[~ok], errors="coerce").dt.strftime("%Y-%m"))
    return out


def _norm_mid(s):
    s = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    sci = s.str.match(r"^\d+(\.\d+)?[eE]\+\d+$")
    if sci.any():
        s = s.where(~sci, pd.to_numeric(s[sci], errors="coerce").map(lambda v: f"{v:.0f}"))
    return s.replace({"nan": "NO MID", "": "NO MID", "None": "NO MID"})


def _parse_dates(s):
    raw = s.astype(str).str.strip().replace({"": None, "nan": None, "NaT": None, "None": None})
    out = pd.to_datetime(raw.str[:10], format="%Y-%m-%d", errors="coerce")
    for fmt in ("%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%b-%Y", "%d-%b-%y", "%m/%d/%y"):
        miss = out.isna() & raw.notna()
        if not miss.any():
            break
        out = out.fillna(pd.to_datetime(raw.where(miss).str.split(" ").str[0], format=fmt, errors="coerce"))
    miss = out.isna() & raw.notna()
    if miss.any():
        num = pd.to_numeric(raw.where(miss), errors="coerce")
        out = out.fillna(pd.to_datetime(num.where(num.between(20000, 80000)), unit="D", origin="1899-12-30",
                                        errors="coerce"))
    return out


def file_sig(src):
    """Fingerprint of a data source – changes whenever the file is replaced, which forces a reload."""
    if isinstance(src, str) and os.path.exists(src):
        stt = os.stat(src)
        return (float(stt.st_mtime), int(stt.st_size))
    return (str(getattr(src, "name", "")), int(getattr(src, "size", 0) or 0))


@st.cache_resource(show_spinner="Loading Card MIS…", max_entries=2)
def load_card(name, src, sig=None):
    d = _read_any(src, name)
    d.columns = [_clean_col(c) for c in d.columns]
    if not is_card(d.columns):
        raise ValueError(f"{name} is not a Card MIS file (missing required columns).")
    d["YEAR_MONTH"] = _norm_ym(d["YEAR_MONTH"])
    for c in ["TOTAL_VOLUME", "TOTAL_COUNT", "MDR", "INTERCHANGE_RATE"]:
        d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", ""), errors="coerce").fillna(0)
    if SUB_COL not in d.columns:
        d[SUB_COL] = d["PF_DM_NAME"]
    d[MID_COL] = _norm_mid(d["CARD_ACCEPTOR_ID"]) if "CARD_ACCEPTOR_ID" in d.columns else "NO MID"
    d["MCC"] = (d["MCC"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
                if "MCC" in d.columns else "N/A")
    if DATE_COL in d.columns:
        d[DATE_COL] = _parse_dates(d[DATE_COL])
    d["MDR_X_VOL"] = d["MDR"] * d["TOTAL_VOLUME"]
    d["IC_X_VOL"] = d["INTERCHANGE_RATE"] * d["TOTAL_VOLUME"]
    d = d.dropna(subset=["YEAR_MONTH"])
    for k in AGG_KEYS[1:]:
        d[k] = d[k].fillna("UNTAGGED").astype(str).str.strip()
    aggs = dict(TOTAL_VOLUME=("TOTAL_VOLUME", "sum"), TOTAL_COUNT=("TOTAL_COUNT", "sum"),
                MDR_X_VOL=("MDR_X_VOL", "sum"), IC_X_VOL=("IC_X_VOL", "sum"))
    if DATE_COL in d.columns:
        aggs[DATE_COL] = (DATE_COL, "max")
    return d.groupby(AGG_KEYS, as_index=False, sort=False).agg(**aggs)


def _sniff_header(path):
    if path.lower().endswith((".xlsx", ".xls")):
        return list(_read_any(path, path, nrows=5).columns)
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=enc) as fh:
                lines = [fh.readline() for _ in range(15)]
            ln = lines[_header_row(lines)].strip()
            return ln.split(max(SEPS, key=ln.count))
        except UnicodeDecodeError:
            continue
    return []


@st.cache_data(ttl=60)
def scan_repo():
    found = []
    for d in SCAN_DIRS:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            p = os.path.normpath(os.path.join(d, f))
            if not f.lower().endswith((".csv", ".xlsx", ".xls")) or f.startswith("~$") or p in [a[0] for a in found]:
                continue
            try:
                hdr = [_clean_col(h) for h in _sniff_header(p)]
            except Exception:
                continue
            if is_card(hdr):
                found.append((p, DATE_COL in hdr, os.path.getmtime(p)))
    return [p for p, _, _ in sorted(found, key=lambda x: (x[1], x[2]), reverse=True)]


# ================================================================ HELPERS
def prev_month(ym, n=1):
    return str(pd.Period(ym, "M") - n)


def fmt_php(x):
    if pd.isna(x):
        return "-"
    if abs(x) < 0.5:
        return "₱0"
    sign = "-" if x < 0 else ""
    x = abs(x)
    for div, s in [(1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if x >= div:
            return f"{sign}₱{x/div:,.2f}{s}"
    return f"{sign}₱{x:,.0f}"


def fmt_delta(x):
    if pd.isna(x) or abs(x) < 0.5:
        return "₱0"
    return ("+" if x > 0 else "") + fmt_php(x)


def money_table(t, fmt, height=None):
    kw = dict(width="stretch", hide_index=True)
    if height:
        kw["height"] = height
    st.dataframe(t.style.format(fmt, na_rep="-"), **kw)


def data_max_tran_date(d, ym):
    if DATE_COL not in d.columns:
        return None
    s = d.loc[d["YEAR_MONTH"] == ym, DATE_COL].dropna()
    p = pd.Period(ym, "M")
    s = s[(s >= p.start_time) & (s <= p.end_time)]
    return s.max().date() if not s.empty else None


def _main_attr(d, keys, col):
    t = (d.groupby(keys + [col], dropna=False).TOTAL_VOLUME.sum().reset_index()
         .sort_values("TOTAL_VOLUME", ascending=False).drop_duplicates(keys))
    return t[keys + [col]]


def profit_table(d, keys, opex_bps):
    keys = keys if isinstance(keys, list) else [keys]
    g = d.groupby(keys, dropna=False).agg(
        VOLUME=("TOTAL_VOLUME", "sum"), TXN_COUNT=("TOTAL_COUNT", "sum"),
        MDR_REV=("MDR_X_VOL", "sum"), IC_COST=("IC_X_VOL", "sum"),
        MONTHS=("YEAR_MONTH", "nunique")).reset_index()
    g = g[g.VOLUME > 0].copy()
    if g.empty:
        return g
    g["NET_REV"] = g.MDR_REV - g.IC_COST
    g["OPEX"] = g.VOLUME * opex_bps / 1e4
    g["CONTRIB"] = g.NET_REV - g.OPEX
    g["WTD_MDR"] = g.MDR_REV / g.VOLUME
    g["WTD_IC"] = g.IC_COST / g.VOLUME
    g["SPREAD_BPS"] = g.NET_REV / g.VOLUME * 1e4
    g["MARGIN_BPS"] = g.CONTRIB / g.VOLUME * 1e4
    g["TICKET"] = g.VOLUME / g.TXN_COUNT.where(g.TXN_COUNT > 0)
    g["NAME"] = g[keys].astype(str).agg(" › ".join, axis=1)
    if "INDUSTRY" not in keys:
        g = g.merge(_main_attr(d, keys, "INDUSTRY"), on=keys, how="left")
    if "MCC" not in keys:
        g = g.merge(_main_attr(d, keys, "MCC"), on=keys, how="left")
    return g


def assign_quadrants(g, pareto_pct, hurdle_bps):
    g = g.sort_values("VOLUME", ascending=False).copy()
    share = g.VOLUME / g.VOLUME.sum()
    g["VOL_SHARE"] = share
    g["HIGH_VOL"] = (share.cumsum() - share) < pareto_pct / 100
    vol_cut = g.loc[g.HIGH_VOL, "VOLUME"].min() if g.HIGH_VOL.any() else g.VOLUME.max()
    prof = g.MARGIN_BPS >= hurdle_bps
    q = list(QUAD_COLORS)
    g["QUADRANT"] = np.select([g.HIGH_VOL & prof, g.HIGH_VOL & ~prof, ~g.HIGH_VOL & prof], q[:3], default=q[3])
    return g, vol_cut


def seg_level_picker(prefix, allow_all=False):
    cA, cB = st.columns([1.5, 2])
    opts = (["All"] if allow_all else []) + ["Direct Merchant", "Payment Facilitator"]
    seg = cA.radio("Segment", opts, horizontal=True, key=f"{prefix}_seg")
    lv = {"Merchant / PF": ["PF_DM_NAME"]}
    if seg == "Payment Facilitator":
        lv.update({"MID": ["PF_DM_NAME", MID_COL], "Sub-merchant": ["PF_DM_NAME", SUB_COL]})
    lvl = cB.radio("Level", list(lv), horizontal=True, key=f"{prefix}_lvl_{seg}")
    d = dper if seg == "All" else dper[dper.PF_DM_TAG == seg]
    return seg, lv[lvl], d


# ---------------- deposit revenue
for _k, _v in DEP_DEFAULTS.items():                     # initialise once so every part reads the same values
    st.session_state.setdefault(_k, _v)


def _dep(k):
    """Current deposit setting: the live widget value if on screen, else the saved value (kept across sections)."""
    return st.session_state.get(f"w_{k}", st.session_state[k])


def dep_components():
    """Net deposit revenue (bps p.a. of ADB) from the section ② B settings."""
    if _dep("dep_mode") == "Enter directly (bps p.a.)":
        return float(_dep("dep_direct")), None
    earn, paid, rr, other = (float(_dep("dep_earn")), float(_dep("dep_paid")), float(_dep("dep_rr")),
                             float(_dep("dep_other")))
    gross = earn * 100 * (1 - rr / 100)                  # bps earned on the investable (non-reserve) portion
    net = gross - paid * 100 - other
    return net, {"Earning / FTP rate": earn * 100, "Less: reserve drag": -(earn * 100 - gross),
                 "Less: interest paid": -paid * 100, "Less: other deposit costs": -other, "Net deposit revenue": net}


def required_adb(annual_shortfall, dep_bps):
    """Average deposit balance whose annual revenue (dep_bps p.a.) equals the annual shortfall."""
    if dep_bps <= 0:
        return np.nan
    return np.maximum(annual_shortfall, 0) / (dep_bps / 1e4)


# ================================================================ SIDEBAR
st.sidebar.title("Profitability")
if MAIN_APP_URL:
    st.sidebar.markdown(f"[← Back to main dashboard]({MAIN_APP_URL})")
upload = st.sidebar.file_uploader("Upload Card MIS CSV (optional – overrides repo file)", type=["csv", "xlsx"],
                                  key="up_card")
if st.sidebar.button("Re-scan repo files / reload data"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()
cands = scan_repo()
if upload is not None:
    src_name, src = upload.name, upload
elif cands:
    src_name = (st.sidebar.selectbox("Card MIS file to use", cands, key="card_file") if len(cands) > 1
                else cands[0])
    src = src_name
else:
    st.info("No Card MIS file found in the repo – upload one in the sidebar.")
    st.stop()
try:
    card_raw = load_card(src_name, src, file_sig(src))
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()
_sig = file_sig(src)
st.sidebar.caption(f"✅ **{src_name}** → Card MIS · months {card_raw.YEAR_MONTH.min()} → {card_raw.YEAR_MONTH.max()}"
                   + (f" · file updated {pd.Timestamp(_sig[0], unit='s'):%Y-%m-%d %H:%M} UTC"
                      if isinstance(_sig[0], float) else " · uploaded file"))

MONTHS = sorted(card_raw["YEAR_MONTH"].dropna().unique())
LATEST_M = MONTHS[-1]
_lp = pd.Period(LATEST_M, "M")
DIM_LATEST = calendar.monthrange(_lp.year, _lp.month)[1]
auto_dt = data_max_tran_date(card_raw, LATEST_M)
card_asof = auto_dt or date(_lp.year, _lp.month, DIM_LATEST)
PARTIAL = card_asof.day < DIM_LATEST
st.sidebar.caption(f"Latest month {LATEST_M}: data as of **{card_asof:%b %d, %Y}**"
                   + ("" if auto_dt else f" (no {DATE_COL} – assumed full month)"))
cur_m = st.sidebar.selectbox("Reporting month", MONTHS, index=len(MONTHS) - 1, key="cur_m")
include_credits = st.sidebar.checkbox("Net off credit (refund) transactions", value=True)
df = card_raw if include_credits else card_raw[card_raw["TRXN_CODE"] == "Sale Transaction"]
cp = pd.Period(cur_m, "M")
CY, END_MM = cp.year, cp.month
ytd_lbl = f"Jan–{calendar.month_abbr[END_MM]}"

PER = st.sidebar.radio("Period", ["YTD", "L12M", "MONTH"], key="per",
                       format_func={"YTD": f"YTD {CY} ({ytd_lbl})", "L12M": "Last 12 months",
                                    "MONTH": f"{cur_m} only"}.get)
if PER == "YTD":
    PER_MONTHS = [m for m in MONTHS if m[:4] == str(CY) and m <= cur_m]
elif PER == "L12M":
    PER_MONTHS = [m for m in MONTHS if prev_month(cur_m, 11) <= m <= cur_m]
else:
    PER_MONTHS = [cur_m]
dper = df[df.YEAR_MONTH.isin(PER_MONTHS)]
PER_LBL = {"YTD": f"YTD {CY}", "L12M": f"L12M to {cur_m}", "MONTH": cur_m}[PER]
M_EQ = len(PER_MONTHS) - ((1 - card_asof.day / DIM_LATEST) if (LATEST_M in PER_MONTHS and PARTIAL) else 0)
ANN = 12 / M_EQ if M_EQ else float("nan")
st.sidebar.caption(f"Period = {len(PER_MONTHS)} month(s) ≈ {M_EQ:.2f} full months → annualise ×{ANN:.2f}")

st.sidebar.divider()
st.sidebar.subheader("Simulated expense")
OPEX_BPS = st.sidebar.number_input(
    "Simulated operating expense (bps of volume)", min_value=0.0, value=0.0, step=5.0, key="opex_bps",
    help="Estimated non-interchange cost per ₱ of volume. Used by the map; pre-fills section ②. 0 = interchange only.")
HAS_OPEX = OPEX_BPS > 0
st.sidebar.caption(f"Margin = MDR − interchange − **{OPEX_BPS:.0f} bps** expense" if HAS_OPEX
                   else "Margin = MDR − interchange (no expense applied)")
REV_LBL = "Contribution (after expense)" if HAS_OPEX else "Net MDR revenue"
MRG_LBL = "Margin after expense (bps)" if HAS_OPEX else "Net MDR margin (bps)"

DEP_BPS, _ = dep_components()
st.sidebar.divider()
st.sidebar.caption(f"Deposit revenue in use: **{DEP_BPS:.0f} bps p.a.** – adjust it in ② → B · Deposit revenue.")

SECTIONS = ["① Profitability Map", "② Floor, Deposits & Repricing"]
st.title("Merchant Acquiring – Profitability")
SEC = st.radio("Section", SECTIONS, horizontal=True, key="sec", label_visibility="collapsed")
st.caption("Basis: **net MDR revenue = Σ(MDR × volume) − Σ(interchange × volume)**"
           + (f", less **simulated expense = volume × {OPEX_BPS:.0f} bps** → **contribution**" if HAS_OPEX else "")
           + f" · {PER_LBL} · actual volumes (not run-rated); annualised figures scale by 12 ÷ months in period.")

# ================================================================ ① PROFITABILITY MAP
if SEC == SECTIONS[0]:
    cA, cB = st.columns(2)
    pareto = cA.select_slider("High volume = top X% of segment volume", [50, 60, 70, 80, 90, 95], value=80,
                              key="prof_pareto")
    hurdle = cB.number_input(f"Hurdle – {MRG_LBL.lower()}", value=0.0, step=5.0, key="prof_hurdle")
    rows = []
    for s in ["Direct Merchant", "Payment Facilitator"]:
        g = profit_table(dper[dper.PF_DM_TAG == s], "PF_DM_NAME", OPEX_BPS)
        if g.empty:
            continue
        below = g.MARGIN_BPS < hurdle
        v = g.VOLUME.sum()
        rows.append({"Segment": s, "Merchants": len(g), "Volume": v, "Gross MDR revenue": g.MDR_REV.sum(),
                     "Interchange": g.IC_COST.sum(), "Net MDR revenue": g.NET_REV.sum(),
                     "Simulated expense": g.OPEX.sum(), "Contribution": g.CONTRIB.sum(),
                     "Wtd MDR": g.MDR_REV.sum() / v, "Wtd IC": g.IC_COST.sum() / v,
                     "Spread (bps)": g.NET_REV.sum() / v * 1e4, "Margin after expense (bps)": g.CONTRIB.sum() / v * 1e4,
                     "# below hurdle": int(below.sum()), "Vol share below hurdle": g.loc[below, "VOLUME"].sum() / v})
    if rows:
        st.subheader(f"Direct Merchants vs Payment Facilitators – {PER_LBL}")
        comp = pd.DataFrame(rows)
        if not HAS_OPEX:
            comp = comp.drop(columns=["Simulated expense", "Contribution", "Margin after expense (bps)"])
        money_table(comp, {"Volume": "{:,.0f}", "Gross MDR revenue": "{:,.0f}", "Interchange": "{:,.0f}",
                           "Net MDR revenue": "{:,.0f}", "Simulated expense": "{:,.0f}", "Contribution": "{:,.0f}",
                           "Wtd MDR": "{:.2%}", "Wtd IC": "{:.2%}", "Spread (bps)": "{:+.1f}",
                           "Margin after expense (bps)": "{:+.1f}", "Vol share below hurdle": "{:.1%}"})
    st.divider()
    seg_p, keys, dseg = seg_level_picker("map")
    g = profit_table(dseg, keys, OPEX_BPS)
    if g.empty:
        st.info("No volume for this segment / period.")
    else:
        g, vol_cut = assign_quadrants(g, pareto, hurdle)
        g["REQ_MDR"] = g.WTD_IC + (OPEX_BPS + hurdle) / 1e4
        tot_v, tot_n, tot_c = g.VOLUME.sum(), g.NET_REV.sum(), g.CONTRIB.sum()
        below = g.MARGIN_BPS < hurdle
        c = st.columns(5)
        c[0].metric(f"Volume ({PER_LBL})", fmt_php(tot_v))
        c[1].metric("Net MDR revenue", fmt_php(tot_n), f"{tot_n / tot_v * 1e4:+.1f} bps (MDR − IC)", delta_color="off")
        c[2].metric("Simulated expense", fmt_php(g.OPEX.sum()), f"{OPEX_BPS:.0f} bps of volume", delta_color="off")
        c[3].metric(REV_LBL, fmt_php(tot_c), f"{tot_c / tot_v * 1e4:+.1f} bps", delta_color="off")
        c[4].metric(f"Below hurdle ({hurdle:+.0f} bps)", f"{int(below.sum()):,} of {len(g):,}",
                    f"{g.loc[below, 'VOLUME'].sum() / tot_v:.1%} of volume", delta_color="off")
        lo, hi = np.nanpercentile(g.MARGIN_BPS, [2, 98])
        lo, hi = min(lo, hurdle - 10), max(hi, hurdle + 10)
        pad = (hi - lo) * 0.08
        g["Y"] = g.MARGIN_BPS.clip(lo - pad, hi + pad)
        g["Shown"] = np.where(g.MARGIN_BPS.between(lo - pad, hi + pad), "in range", "clipped (outlier)")
        g["SIZE"] = g.CONTRIB.abs()
        fig = px.scatter(g, x="VOLUME", y="Y", color="QUADRANT", size="SIZE", size_max=40, log_x=True,
                         symbol="Shown", symbol_map={"in range": "circle", "clipped (outlier)": "triangle-up"},
                         color_discrete_map=QUAD_COLORS, category_orders={"QUADRANT": list(QUAD_COLORS)},
                         hover_name="NAME",
                         hover_data={"VOLUME": ":,.0f", "CONTRIB": ":,.0f", "MARGIN_BPS": ":+.1f",
                                     "WTD_MDR": ":.2%", "WTD_IC": ":.2%", "REQ_MDR": ":.2%", "Y": False,
                                     "SIZE": False, "Shown": False, "QUADRANT": False},
                         labels={"VOLUME": f"Volume ({PER_LBL}, log)", "Y": MRG_LBL, "CONTRIB": REV_LBL,
                                 "MARGIN_BPS": "Margin bps", "REQ_MDR": "MDR needed for hurdle"},
                         title=f"Profitability map – {seg_p} · bubble = |{REV_LBL.lower()}|")
        fig.add_hline(y=hurdle, line_dash="dash", line_color="grey", annotation_text=f"hurdle {hurdle:+.0f} bps")
        if HAS_OPEX:
            fig.add_hline(y=-OPEX_BPS, line_dash="dot", line_color="#999",
                          annotation_text="MDR = interchange", annotation_position="bottom left")
        fig.add_vline(x=vol_cut, line_dash="dash", line_color="grey",
                      annotation_text=f"high-volume cut-off {fmt_php(vol_cut)}")
        st.plotly_chart(fig.update_layout(height=600, legend_title_text=""), width="stretch")
        tbl = g.sort_values("MARGIN_BPS")[["NAME", "QUADRANT", "INDUSTRY", "VOLUME", "TICKET", "WTD_MDR", "WTD_IC",
                                           "REQ_MDR", "SPREAD_BPS", "MARGIN_BPS", "NET_REV", "OPEX", "CONTRIB"]]
        tbl.columns = ["Name", "Quadrant", "Main industry", "Volume", "Avg ticket", "Current MDR", "Wtd IC",
                       "MDR needed for hurdle", "Spread (bps)", "Margin after expense (bps)", "Net MDR revenue",
                       "Simulated expense", "Contribution"]
        if not HAS_OPEX:
            tbl = tbl.drop(columns=["Margin after expense (bps)", "Simulated expense", "Contribution"])
        money_table(tbl, {"Volume": "{:,.0f}", "Avg ticket": "{:,.0f}", "Current MDR": "{:.2%}", "Wtd IC": "{:.2%}",
                          "MDR needed for hurdle": "{:.2%}", "Spread (bps)": "{:+.1f}",
                          "Margin after expense (bps)": "{:+.1f}", "Net MDR revenue": "{:,.0f}",
                          "Simulated expense": "{:,.0f}", "Contribution": "{:,.0f}"}, height=380)
        st.caption(f"**MDR needed for hurdle** = interchange + {OPEX_BPS:.0f} bps expense + {hurdle:+.0f} bps hurdle.")

# ================================================================ ② FLOOR, DEPOSITS & REPRICING
if SEC == SECTIONS[1]:
    st.caption("**A – Floor:** the minimum MDR each merchant should be on. **B – Deposit revenue:** set how much the "
               "bank earns on merchant deposits. **C – Deposit offset:** deposits needed to support an MDR below the "
               "floor. **D – Repricing:** test moving merchants to the floor and the effect of losing volume.")
    seg_f, keys, dseg = seg_level_picker("fr", allow_all=True)
    cA, cB, cC, cD = st.columns(4)
    inc_exp = cA.checkbox("Include simulated expense", value=True, key="fr_inc_exp")
    exp_bps = cB.number_input("Simulated expense (bps of volume)", min_value=0.0, step=5.0,
                              value=float(OPEX_BPS if HAS_OPEX else 80.0), disabled=not inc_exp,
                              key=f"fr_exp_{OPEX_BPS}", help="Pre-filled from the sidebar (80 bps if the sidebar is 0).")
    spread = cC.number_input("Required margin after expense (bps)", value=0.0, step=5.0, key="fr_spread",
                             help="Extra margin on top of interchange + expense. 0 = break-even.")
    ptx = cD.number_input("Per-transaction cost (₱, optional)", value=0.0, step=0.5, key="fr_ptx")
    EXP = exp_bps if inc_exp else 0.0

    g = profit_table(dseg, keys, EXP)
    if g.empty:
        st.info("No volume for this segment / period.")
        st.stop()
    g["FLOOR"] = g.WTD_IC + (EXP + spread) / 1e4 + (ptx / g.TICKET).fillna(0)
    g["GAP_BPS"] = (g.WTD_MDR - g.FLOOR) * 1e4
    g["BELOW"] = g.GAP_BPS < 0
    g["UPLIFT"] = np.where(g.BELOW, (g.FLOOR - g.WTD_MDR) * g.VOLUME, 0.0)
    g["FLOOR_MDR"] = np.maximum(g.WTD_MDR, g.FLOOR)
    g["CONTRIB_AT_FLOOR"] = (g.FLOOR_MDR - g.WTD_IC - EXP / 1e4) * g.VOLUME
    g["ANN_VOL"] = g.VOLUME * ANN
    g["ADB_AT_CURRENT"] = required_adb((g.FLOOR - g.WTD_MDR) * g.ANN_VOL, DEP_BPS)
    g, _ = assign_quadrants(g, 80, 0.0)
    tot_v = g.VOLUME.sum()

    # ================= PART A – FLOOR
    st.subheader("A · Minimum MDR floor")
    st.caption(f"Floor = interchange (merchant-specific) + **{EXP:.0f} bps** expense + **{spread:.0f} bps** required "
               f"margin" + (f" + ₱{ptx:,.2f} ÷ avg ticket" if ptx else "")
               + ". The expense is inside the floor, so it decides who is below and by how much.")
    below = g[g.BELOW]
    c = st.columns(4)
    c[0].metric("Entities below floor", f"{len(below):,} of {len(g):,}",
                f"{below.VOLUME.sum() / tot_v:.1%} of volume", delta_color="off")
    c[1].metric("Vol-weighted floor MDR", f"{(g.FLOOR * g.VOLUME).sum() / tot_v:.2%}",
                f"current {g.MDR_REV.sum() / tot_v:.2%}", delta_color="off")
    c[2].metric(f"Extra MDR revenue at floor ({PER_LBL})", fmt_php(below.UPLIFT.sum()),
                f"annualised {fmt_php(below.UPLIFT.sum() * ANN)}", delta_color="off")
    c[3].metric(f"Contribution after {EXP:.0f} bps expense", fmt_php(g.CONTRIB_AT_FLOOR.sum()),
                f"today {fmt_php(g.CONTRIB.sum())} → at floor", delta_color="off")

    st.markdown("##### Entities priced below their floor – repriced MDR to quote, or deposits to offset")
    adb_col = f"Deposits needed at current MDR (ADB @ {DEP_BPS:.0f} bps)"
    bt = below.sort_values("UPLIFT", ascending=False)[["NAME", "INDUSTRY", "MCC", "VOLUME", "TICKET", "WTD_IC",
                                                        "WTD_MDR", "FLOOR", "GAP_BPS", "CONTRIB",
                                                        "CONTRIB_AT_FLOOR", "UPLIFT", "ADB_AT_CURRENT"]].copy()
    bt.insert(12, "ANN", bt.UPLIFT * ANN)
    bt.columns = ["Name", "Main industry", "Main MCC", "Volume", "Avg ticket", "Wtd IC", "Current MDR",
                  "Repriced MDR (floor)", "Gap (bps)", "Contribution today", "Contribution at floor",
                  "Extra MDR revenue (period)", "Extra MDR revenue (annualised)", adb_col]
    money_table(bt, {"Volume": "{:,.0f}", "Avg ticket": "{:,.0f}", "Wtd IC": "{:.2%}", "Current MDR": "{:.2%}",
                     "Repriced MDR (floor)": "{:.2%}", "Gap (bps)": "{:+.1f}", "Contribution today": "{:,.0f}",
                     "Contribution at floor": "{:,.0f}", "Extra MDR revenue (period)": "{:,.0f}",
                     "Extra MDR revenue (annualised)": "{:,.0f}", adb_col: "{:,.0f}"}, height=360)

    grp = st.radio("Suggested floor by", ["INDUSTRY", "MCC", "TICKET_BAND"], horizontal=True, key="fr_grp",
                   format_func={"INDUSTRY": "Industry", "MCC": "MCC", "TICKET_BAND": "Ticket size band"}.get)
    bands = [0, 500, 2000, 10000, 50000, np.inf]
    blabels = ["< ₱500", "₱500–2K", "₱2K–10K", "₱10K–50K", "≥ ₱50K"]
    g["TICKET_BAND"] = pd.cut(g.TICKET, bands, labels=blabels, right=False).astype(str)

    def _grp(t):
        v = t.VOLUME.sum()
        return pd.Series({
            "Entities": len(t), "Volume": v, "Avg ticket": v / t.TXN_COUNT.sum() if t.TXN_COUNT.sum() else np.nan,
            "Wtd IC": t.IC_COST.sum() / v, "Current wtd MDR": t.MDR_REV.sum() / v,
            "Floor (vol-wtd)": (t.FLOOR * t.VOLUME).sum() / v,
            "Floor (90th pct merchant)": np.nanpercentile(t.FLOOR, 90),
            "Min current MDR": t.WTD_MDR.min(), "# below floor": int(t.BELOW.sum()),
            "Vol below floor": t.loc[t.BELOW, "VOLUME"].sum() / v, "Extra MDR revenue": t.UPLIFT.sum()})

    gs = g.groupby(grp, dropna=False).apply(_grp, include_groups=False).reset_index()
    if grp == "TICKET_BAND":
        gs[grp] = pd.Categorical(gs[grp], [b for b in blabels if b in set(gs[grp])] +
                                 [b for b in gs[grp] if b not in blabels], ordered=True)
        gs = gs.sort_values(grp)
    else:
        gs = gs.sort_values("Volume", ascending=False)
    gs["Headroom (bps)"] = (gs["Current wtd MDR"] - gs["Floor (vol-wtd)"]) * 1e4
    gname = {"INDUSTRY": "Industry", "MCC": "MCC", "TICKET_BAND": "Ticket band"}[grp]
    st.markdown(f"##### Suggested MDR floor by {gname.lower()} – {seg_f}, {PER_LBL}")
    money_table(gs.rename(columns={grp: gname}),
                {"Entities": "{:,.0f}", "Volume": "{:,.0f}", "Avg ticket": "{:,.0f}", "Wtd IC": "{:.2%}",
                 "Current wtd MDR": "{:.2%}", "Floor (vol-wtd)": "{:.2%}", "Floor (90th pct merchant)": "{:.2%}",
                 "Min current MDR": "{:.2%}", "Vol below floor": "{:.1%}", "Extra MDR revenue": "{:,.0f}",
                 "Headroom (bps)": "{:+.1f}"}, height=320)
    with st.expander("Floor charts"):
        top = gs.head(20) if grp != "TICKET_BAND" else gs
        long = pd.concat([pd.DataFrame({gname: top[grp].astype(str), "Rate": top[c_], "Series": c_})
                          for c_ in ["Wtd IC", "Floor (vol-wtd)", "Current wtd MDR"]])
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.bar(long, x=gname, y="Rate", color="Series", barmode="group",
                               color_discrete_map={"Wtd IC": "#A9B8C9", "Floor (vol-wtd)": RR_COLOR,
                                                   "Current wtd MDR": "#1F4E79"},
                               title=f"Interchange vs floor vs current MDR by {gname.lower()}")
                        .update_yaxes(tickformat=".2%").update_xaxes(type="category")
                        .update_layout(height=440, legend_title_text=""), width="stretch")
        gg = g[g.TICKET > 0].copy()
        gg["Status"] = gg.BELOW.map({True: "Below floor", False: "At / above floor"})
        gg["GAP_PLOT"] = gg.GAP_BPS.clip(*np.nanpercentile(gg.GAP_BPS, [2, 98]))
        c2.plotly_chart(px.scatter(gg, x="TICKET", y="GAP_PLOT", color="Status", size="VOLUME", size_max=30,
                                   log_x=True, color_discrete_map={"Below floor": "#C0392B",
                                                                   "At / above floor": "#2E8B57"},
                                   hover_name="NAME", hover_data={"GAP_BPS": ":+.1f", "WTD_MDR": ":.2%",
                                                                  "FLOOR": ":.2%", "GAP_PLOT": False},
                                   labels={"TICKET": "Average ticket (₱, log)", "GAP_PLOT": "Current MDR − floor (bps)"},
                                   title="Gap to floor by ticket size")
                        .add_hline(y=0, line_dash="dash", line_color="grey")
                        .update_layout(height=440, legend_title_text=""), width="stretch")
    cA, cB = st.columns(2)
    cA.download_button("Download below-floor list (CSV)", bt.to_csv(index=False).encode(),
                       file_name="below_floor_merchants.csv", key="fr_dl1")
    cB.download_button("Download floor by group (CSV)", gs.to_csv(index=False).encode(),
                       file_name=f"mdr_floor_by_{grp.lower()}.csv", key="fr_dl2")

    # ================= PART B – DEPOSIT REVENUE
    st.divider()
    st.subheader("B · Deposit revenue")
    st.caption("How much the bank earns a year per ₱ of a merchant's average deposit balance (ADB). Used in C to size "
               "the deposits that offset an MDR below the floor, and in the A table. Settings are kept when you "
               "switch sections.")

    def _w(fn, label, k, **kw):
        v = fn(label, value=st.session_state[k], key=f"w_{k}", **kw)
        st.session_state[k] = v
        return v

    cA, cB = st.columns([1.3, 2.7])
    mode = cA.radio("How to set it", ["Enter directly (bps p.a.)", "Build up from rates"],
                    index=["Enter directly (bps p.a.)", "Build up from rates"].index(st.session_state["dep_mode"]),
                    key="w_dep_mode")
    st.session_state["dep_mode"] = mode
    direct = mode == "Enter directly (bps p.a.)"
    with cB:
        c = st.columns(5)
        _w(c[0].number_input, "Deposit revenue (bps p.a.)", "dep_direct", min_value=0.0, step=25.0,
           disabled=not direct, help="Net annual revenue per ₱ of ADB, e.g. 300 = ₱3 a year per ₱100.")
        _w(c[1].number_input, "Earning / FTP rate (% p.a.)", "dep_earn", min_value=0.0, step=0.25, format="%.2f",
           disabled=direct, help="Rate the bank credits / earns on deposit funds (e.g. FTP or reinvestment yield).")
        _w(c[2].number_input, "Interest paid to merchant (% p.a.)", "dep_paid", min_value=0.0, step=0.05,
           format="%.2f", disabled=direct)
        _w(c[3].number_input, "Reserve requirement (%)", "dep_rr", min_value=0.0, max_value=100.0, step=1.0,
           disabled=direct, help="Share of the deposit that can't be invested (earns nothing).")
        _w(c[4].number_input, "Other deposit costs (bps p.a.)", "dep_other", min_value=0.0, step=5.0,
           disabled=direct, help="e.g. deposit insurance, servicing.")
    DEP_BPS, parts = dep_components()
    c = st.columns(3)
    c[0].metric("Deposit revenue in use", f"{DEP_BPS:.0f} bps p.a.",
                "entered directly" if direct else "built up from rates", delta_color="off")
    c[1].metric("Earned a year on ₱1M ADB", fmt_php(1e6 * DEP_BPS / 1e4))
    c[2].metric("ADB to offset 10 bps of MDR", f"{10 / DEP_BPS:.2f}× annual volume" if DEP_BPS > 0 else "n/a",
                f"₱100M volume → {fmt_php(100e6 * 10 / DEP_BPS)}" if DEP_BPS > 0 else None, delta_color="off")
    if DEP_BPS <= 0:
        st.warning("Deposit revenue is 0 or negative – deposits can't offset an MDR shortfall. Adjust the rates above.")
    if parts:
        wf = pd.DataFrame({"Step": list(parts), "bps": list(parts.values())})
        wf["kind"] = ["absolute"] + ["relative"] * (len(wf) - 2) + ["total"]

        fw = go.Figure(go.Waterfall(x=wf.Step, y=wf.bps, measure=wf.kind, text=[f"{v:+.0f}" for v in wf.bps],
                                    textposition="outside"))
        st.plotly_chart(fw.update_layout(title="Deposit revenue build-up (bps p.a. of ADB)", height=340,
                                         showlegend=False), width="stretch")

    # ================= PART C – DEPOSIT OFFSET
    st.divider()
    st.subheader("C · Deposit offset – deposits needed to support a given MDR")
    st.caption(f"**Required ADB = (floor − proposed MDR) × annual card volume ÷ deposit revenue ({DEP_BPS:.0f} bps "
               f"p.a., from B)**. Annual volume = {PER_LBL} volume × {ANN:.2f}.")
    pick = st.selectbox("Merchant / entity", g.sort_values("VOLUME", ascending=False).NAME.tolist(), key="dep_pick")
    r = g[g.NAME == pick].iloc[0]
    cA, cB, cC = st.columns(3)
    how = cA.radio("Proposed MDR set as", ["Fixed MDR (%)", "bps below floor", "Current MDR"], key="dep_how")
    if how == "Fixed MDR (%)":
        prop = cB.number_input("Proposed MDR (%)", min_value=0.0, value=round(float(r.WTD_MDR) * 100, 2),
                               step=0.05, format="%.2f", key=f"dep_mdr_{pick}") / 100
    elif how == "bps below floor":
        prop = r.FLOOR - cB.number_input("Bps below the floor", min_value=0.0, value=50.0, step=5.0,
                                         key="dep_below") / 1e4
    else:
        prop = float(r.WTD_MDR)
        cB.caption(f"Current MDR = {prop:.2%}")
    have_adb = cC.number_input("Merchant's current ADB (₱, optional)", min_value=0.0, value=0.0, step=100000.0,
                               key=f"dep_have_{pick}", help="Existing average deposit balance – shows the remaining gap.")
    ann_vol = r.ANN_VOL
    gap_bps = (r.FLOOR - prop) * 1e4
    shortfall = max(0.0, (r.FLOOR - prop) * ann_vol)
    adb = required_adb(shortfall, DEP_BPS)
    c = st.columns(5)
    c[0].metric("Annualised volume", fmt_php(ann_vol), f"{PER_LBL} × {ANN:.2f}", delta_color="off")
    c[1].metric("Floor MDR", f"{r.FLOOR:.2%}", f"interchange {r.WTD_IC:.2%} + {EXP:.0f} + {spread:.0f} bps",
                delta_color="off")
    c[2].metric("Proposed MDR", f"{prop:.2%}",
                f"{gap_bps:.1f} bps below floor" if gap_bps > 0 else "at / above floor – no deposits needed",
                delta_color="off")
    c[3].metric("Annual shortfall to floor", fmt_php(shortfall), delta_color="off")
    c[4].metric(f"Deposits needed (ADB @ {DEP_BPS:.0f} bps)", fmt_php(adb) if shortfall > 0 else "₱0",
                (f"vs current ADB {fmt_php(have_adb)} → gap {fmt_php(max(0.0, adb - have_adb))}"
                 if have_adb and shortfall > 0 else "average balance to hold all year"), delta_color="off")
    if have_adb > 0 and DEP_BPS > 0 and ann_vol > 0:
        min_mdr = r.FLOOR - have_adb * DEP_BPS / 1e4 / ann_vol
        st.caption(f"With the merchant's current ADB of **{fmt_php(have_adb)}**, the lowest MDR that still meets the "
                   f"floor is **{max(min_mdr, 0):.2%}** ({(r.FLOOR - min_mdr) * 1e4:.1f} bps below the floor).")

    c1, c2 = st.columns(2)
    mdr_grid = np.round(np.arange(max(0.0, r.WTD_IC - 0.002), r.FLOOR + 0.00001, 0.0005), 6)
    curve = pd.DataFrame({"MDR": mdr_grid,
                          "Deposits needed (ADB)": [required_adb((r.FLOOR - m) * ann_vol, DEP_BPS) for m in mdr_grid]})
    fc = px.line(curve, x="MDR", y="Deposits needed (ADB)", markers=True,
                 title=f"{pick} – deposits needed at each MDR ({DEP_BPS:.0f} bps deposit revenue)")
    fc.add_vline(x=prop, line_dash="dot", line_color=RR_COLOR, annotation_text=f"proposed {prop:.2%}")
    fc.add_vline(x=r.FLOOR, line_dash="dash", line_color="grey", annotation_text=f"floor {r.FLOOR:.2%}")
    if have_adb:
        fc.add_hline(y=have_adb, line_dash="dash", line_color="#2E8B57", annotation_text="current ADB")
    c1.plotly_chart(fc.update_xaxes(tickformat=".2%").update_layout(height=380, yaxis_title="₱ average balance"),
                    width="stretch")
    dep_grid = [b for b in [100, 150, 200, 250, 300, 350, 400, 500] if b > 0]
    if DEP_BPS > 0 and round(DEP_BPS) not in dep_grid:
        dep_grid = sorted(dep_grid + [round(DEP_BPS)])
    sens = pd.DataFrame({"Deposit revenue (bps)": dep_grid,
                         "Deposits needed (ADB)": [required_adb(shortfall, b) for b in dep_grid]})
    sens["In use"] = sens["Deposit revenue (bps)"].eq(round(DEP_BPS)).map({True: "In use", False: "Alternative"})
    c2.plotly_chart(px.bar(sens, x="Deposit revenue (bps)", y="Deposits needed (ADB)", color="In use",
                           color_discrete_map={"In use": RR_COLOR, "Alternative": "#A9B8C9"},
                           text=sens["Deposits needed (ADB)"].map(fmt_php),
                           title=f"{pick} – deposits needed vs deposit revenue (same {gap_bps:.0f} bps gap)")
                    .update_xaxes(type="category").update_layout(height=380, legend_title_text="",
                                                                 yaxis_title="₱ average balance"), width="stretch")

    st.markdown("##### Deposit-offset table – below-floor entities at a proposed price")
    cA, cB = st.columns(2)
    tbl_mode = cA.radio("Price each merchant at", ["Current MDR", "Floor − X bps"], horizontal=True, key="dep_tbl_mode")
    x_bps = cB.number_input("X (bps below floor)", min_value=0.0, value=50.0, step=5.0, key="dep_tbl_x",
                            disabled=tbl_mode == "Current MDR")
    dt = g[g.BELOW].copy() if tbl_mode == "Current MDR" else g.copy()
    dt["PROP"] = dt.WTD_MDR if tbl_mode == "Current MDR" else dt.FLOOR - x_bps / 1e4
    dt["SHORT"] = np.maximum(0, (dt.FLOOR - dt.PROP) * dt.ANN_VOL)
    dt["ADB"] = required_adb(dt.SHORT, DEP_BPS)
    dt = dt[dt.SHORT > 0].sort_values("ADB", ascending=False)
    st.metric(f"Total deposits needed ({len(dt):,} entities)", fmt_php(dt.ADB.sum()),
              f"to cover {fmt_php(dt.SHORT.sum())} a year at {DEP_BPS:.0f} bps", delta_color="off")
    dtab = dt[["NAME", "INDUSTRY", "ANN_VOL", "WTD_IC", "FLOOR", "PROP", "SHORT", "ADB"]].copy()
    dtab.insert(6, "GAP", (dtab.FLOOR - dtab.PROP) * 1e4)
    dtab.columns = ["Name", "Main industry", "Annualised volume", "Wtd IC", "Floor MDR", "Proposed MDR",
                    "Bps below floor", "Annual shortfall", f"Deposits needed (ADB @ {DEP_BPS:.0f} bps)"]
    money_table(dtab, {"Annualised volume": "{:,.0f}", "Wtd IC": "{:.2%}", "Floor MDR": "{:.2%}",
                       "Proposed MDR": "{:.2%}", "Bps below floor": "{:.1f}", "Annual shortfall": "{:,.0f}",
                       f"Deposits needed (ADB @ {DEP_BPS:.0f} bps)": "{:,.0f}"}, height=340)
    st.download_button("Download deposit-offset table (CSV)", dtab.to_csv(index=False).encode(),
                       file_name="deposit_offset.csv", key="dep_dl")

    # ================= PART D – REPRICING
    st.divider()
    st.subheader("D · Repricing simulator")
    st.caption(f"Simulated = (new MDR − interchange [− {EXP:.0f} bps expense]) × retained volume. Lost volume takes "
               "its interchange and expense with it. Default = move everyone below the floor up to it.")
    cA, cB = st.columns([1.2, 2.8])
    mode = cA.radio("Who to reprice", ["Below the floor (Part A)", "Industry", "Quadrant", "Specific names",
                                       "Everyone in segment"], key="sim_mode")
    if mode == "Below the floor (Part A)":
        sel = g.BELOW.copy()
        cB.caption(f"{int(sel.sum()):,} entities below the floor above.")
    elif mode == "Industry":
        sel = g.INDUSTRY.isin(cB.multiselect("Industries", sorted(g.INDUSTRY.dropna().unique()), key="sim_ind"))
    elif mode == "Quadrant":
        sel = g.QUADRANT.isin(cB.multiselect("Quadrants (80% volume cut-off, 0 bps margin after expense)",
                                             list(QUAD_COLORS), default=[list(QUAD_COLORS)[1]], key="sim_quad"))
    elif mode == "Specific names":
        sel = g.NAME.isin(cB.multiselect("Entities", g.sort_values("VOLUME", ascending=False).NAME.tolist(),
                                         key="sim_names"))
    else:
        sel = pd.Series(True, index=g.index)
    min_vol = cB.number_input("…and with period volume of at least (₱)", value=0.0, step=100000.0, key="sim_minvol")
    sel &= g.VOLUME >= min_vol

    cA, cB, cC = st.columns([1.6, 1.2, 1.2])
    action = cA.radio("Pricing action", ["Raise to floor (Part A)", "Add bps to current MDR",
                                         "Set MDR to a fixed rate"], key="sim_act")
    if action == "Raise to floor (Part A)":
        new = g.FLOOR_MDR
        cB.caption("Uses the floor settings above.")
    elif action == "Add bps to current MDR":
        new = g.WTD_MDR + cB.number_input("Increase (bps)", value=10.0, step=5.0, key="sim_add") / 1e4
    else:
        new = pd.Series(cB.number_input("New MDR (%)", value=2.00, step=0.05, format="%.2f", key="sim_set") / 100,
                        index=g.index)
    attr = cC.slider("Volume lost from merchants whose MDR rises (%)", 0, 60, 10, key="sim_attr") / 100

    g["NEW_MDR"] = np.where(sel, new, g.WTD_MDR)
    g["CHANGED"] = sel & (g.NEW_MDR.round(8) != g.WTD_MDR.round(8))
    g["UP"] = g.NEW_MDR > g.WTD_MDR + 1e-10
    g["NEW_VOL"] = np.where(g.UP, g.VOLUME * (1 - attr), g.VOLUME)
    g["NEW_NET"] = (g.NEW_MDR - g.WTD_IC) * g.NEW_VOL
    g["NEW_CONTRIB"] = g.NEW_NET - g.NEW_VOL * EXP / 1e4
    g["DELTA_NET"] = g.NEW_NET - g.NET_REV
    g["DELTA"] = g.NEW_CONTRIB - g.CONTRIB
    ch = g[g.CHANGED]
    SHOW_EXP = EXP > 0
    if ch.empty:
        st.info("No entities are repriced with these settings.")
    else:
        def _be(cur_grp, full_grp):
            full_grp = 0.0 if abs(full_grp) < 1 else full_grp
            if full_grp <= 0:
                return "n/a – new price only breaks even (or below)"
            if cur_grp <= 0:
                return "any – group earns ≤ 0 today"
            return f"{max(0.0, 1 - cur_grp / full_grp):.1%}"

        be_net = _be(ch.NET_REV.sum(), ((ch.NEW_MDR - ch.WTD_IC) * ch.VOLUME).sum())
        be_con = _be(ch.CONTRIB.sum(), ((ch.NEW_MDR - ch.WTD_IC - EXP / 1e4) * ch.VOLUME).sum())
        c = st.columns(3)
        c[0].metric("Entities repriced", f"{len(ch):,} of {len(g):,}",
                    f"{ch.VOLUME.sum() / tot_v:.1%} of volume", delta_color="off")
        c[1].metric("Break-even volume loss – net of interchange", be_net,
                    "above this, net MDR revenue falls", delta_color="off")
        if SHOW_EXP:
            c[2].metric(f"Break-even volume loss – net of {EXP:.0f} bps expense", be_con,
                        "above this, contribution falls", delta_color="off")
        measures = [("Net of interchange (net MDR revenue)", "NET_REV", "NEW_NET", "bps of volume (MDR − IC)", 0.0)]
        if SHOW_EXP:
            measures.append((f"Net of interchange + {EXP:.0f} bps expense (contribution)", "CONTRIB",
                             "NEW_CONTRIB", f"bps after {EXP:.0f} bps expense", EXP))
        rep_mask = g.CHANGED
        n_rep, n_not = int(rep_mask.sum()), int((~rep_mask).sum())
        for title, cur_col, new_col, bps_lbl, _ in measures:
            st.markdown(f"**{title}**")
            for lbl, m in [(f"Repriced ({n_rep:,})", rep_mask), (f"Not repriced ({n_not:,})", ~rep_mask),
                           ("Total", pd.Series(True, index=g.index))]:
                cur_v, new_v = g.loc[m, cur_col].sum(), g.loc[m, new_col].sum()
                vol = g.loc[m, "VOLUME"].sum()
                chg = new_v - cur_v
                c = st.columns([1.1, 2, 2, 2])
                c[0].markdown(f"<div style='padding-top:1.6rem;font-weight:{700 if lbl == 'Total' else 500}'>"
                              f"{lbl}</div>", unsafe_allow_html=True)
                c[1].metric(f"Current ({PER_LBL})", fmt_php(cur_v),
                            f"{cur_v / vol * 1e4:+.1f} {bps_lbl}" if vol else None, delta_color="off")
                c[2].metric("Simulated", fmt_php(new_v),
                            f"{fmt_delta(chg)} vs current" if abs(chg) >= 0.5 else "unchanged",
                            delta_color="normal" if abs(chg) >= 0.5 else "off")
                c[3].metric("Annualised change", fmt_delta(chg * ANN), f"×{ANN:.2f} of period", delta_color="off")
        st.caption("**Repriced** = merchants whose MDR changes in this scenario. **Not repriced** = everyone else in the "
                   "segment (unchanged). At break-even floor pricing (0 bps margin) the repriced group's simulated "
                   "contribution is ₱0 – any positive total comes from the not-repriced merchants.")
        xs = np.linspace(0, 0.6, 61)
        up, dn = g[g.UP], g[~g.UP]
        sens_cols = st.columns(len(measures))
        for col, (title, cur_col, new_col, _, exp_bps) in zip(sens_cols, measures):
            unit = (up.NEW_MDR - up.WTD_IC - exp_bps / 1e4) * up.VOLUME
            base = ((dn.NEW_MDR - dn.WTD_IC - exp_bps / 1e4) * dn.VOLUME).sum()
            ys = [base + (unit * (1 - a)).sum() for a in xs]
            cur_v = g[cur_col].sum()
            f1 = px.line(pd.DataFrame({"Volume lost": xs, "₱": ys}), x="Volume lost", y="₱",
                         title=f"Sensitivity – {title.split(' (')[0].lower()}")
            f1.update_traces(line_color="#1F4E79" if exp_bps == 0 else "#2E8B57", line_width=3)
            f1.add_hline(y=cur_v, line_dash="dash", line_color="grey", annotation_text=f"current {fmt_php(cur_v)}")
            f1.add_vline(x=attr, line_dash="dot", line_color=RR_COLOR, annotation_text=f"assumed {attr:.0%}")
            col.plotly_chart(f1.update_xaxes(tickformat=".0%").update_layout(height=400, yaxis_title=None),
                             width="stretch")
        top = ch.reindex(ch.DELTA.abs().sort_values(ascending=False).index).head(15).sort_values("DELTA")
        st.plotly_chart(px.bar(top, x="DELTA", y="NAME", orientation="h",
                               title=f"Largest changes in {'contribution' if SHOW_EXP else 'net MDR revenue'} (₱, period)",
                               color=(top.DELTA >= 0).map({True: "Gain", False: "Loss"}),
                               color_discrete_map={"Gain": "#2E8B57", "Loss": "#C0392B"})
                        .update_layout(height=420, showlegend=False).update_yaxes(type="category", title=None),
                        width="stretch")
        tbl = ch.sort_values("DELTA", ascending=False)[
            ["NAME", "INDUSTRY", "VOLUME", "NEW_VOL", "WTD_IC", "WTD_MDR", "NEW_MDR", "NET_REV", "NEW_NET",
             "DELTA_NET", "MARGIN_BPS", "CONTRIB", "NEW_CONTRIB", "DELTA"]].copy()
        tbl.insert(11, "NEW_BPS", (tbl.NEW_MDR - tbl.WTD_IC) * 1e4 - EXP)
        tbl["ANN_DELTA"] = tbl.DELTA * ANN
        tbl.columns = ["Name", "Main industry", "Volume", "Retained volume", "Wtd IC", "Current MDR", "New MDR",
                       "Net MDR rev – current", "Net MDR rev – new", "Δ net MDR rev",
                       "Margin after expense – current (bps)", "Margin after expense – new (bps)",
                       "Contribution – current", "Contribution – new", "Δ contribution (period)",
                       "Δ contribution (annualised)"]
        if not SHOW_EXP:
            tbl = tbl.drop(columns=["Margin after expense – current (bps)", "Margin after expense – new (bps)",
                                    "Contribution – current", "Contribution – new", "Δ contribution (period)",
                                    "Δ contribution (annualised)"])
        money_table(tbl, {c_: ("{:.2%}" if c_ in ("Wtd IC", "Current MDR", "New MDR") else
                               "{:+.1f}" if "bps" in c_ else "{:+,.0f}" if c_.startswith("Δ") else "{:,.0f}")
                          for c_ in tbl.columns if c_ not in ("Name", "Main industry")}, height=380)
        st.download_button("Download repricing scenario (CSV)", tbl.to_csv(index=False).encode(),
                           file_name=f"repricing_{PER_LBL.replace(' ', '_')}.csv", key="sim_dl")
