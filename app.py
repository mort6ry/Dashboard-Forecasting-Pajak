"""
Dashboard Streamlit — Peramalan Pajak Dalam Negeri (Realisasi, 2008–2025)

Semua perhitungan (EDA, uji stasioneritas, model, evaluasi, diagnostik residual, peramalan)
memakai logika dan parameter yang SAMA dengan notebook
`Pajak_Dalam_Negeri_EDA_Modeling_Gabungan.ipynb`. Output notebook (data/reference/*.csv)
dipakai hanya sebagai pembanding pada bagian "Verifikasi konsistensi".

Versi ini hanya mengubah TAMPILAN (UI/UX): tema netral, kontrol di dekat grafik,
ringkasan di bagian atas, dan penjelasan singkat di tiap bagian. Logika model tidak diubah.

Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import html
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Peramalan Pajak Dalam Negeri", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

# =============================================================================
# KONFIGURASI — nilai identik dengan notebook (jangan diubah agar hasil konsisten)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_CSV = BASE_DIR / "data" / "processed" / "pajak_dalam_negeri.csv"
REF_DIR = BASE_DIR / "data" / "reference"

TARGET = "Pajak_Dalam_Negeri"
TARGET_LABEL = "Pajak Dalam Negeri"
UNIT = "Triliun Rp"
FREQ = "YS"

TEST_SIZE = 4           # 2022-2025 sebagai test set
FORECAST_H = 5          # horizon default notebook (tahun)
ALPHA = 0.05            # interval kepercayaan 95%
USE_LOG = True
SELECT_METRIC = "RMSE"
MAX_P, MAX_Q = 2, 2
ROLLING_MIN_TRAIN = 10
ROLL_WINDOW = 3         # default jendela rolling (notebook)
STL_PERIOD = 3          # default periode STL (notebook)
HP_LAMBDA = 6.25        # lambda Ravn–Uhlig untuk data tahunan
OUTLIER_W = 5
MAX_H_SLIDER = 10

Z = stats.norm.ppf(1 - ALPHA / 2)

# =============================================================================
# PALET WARNA NETRAL (hanya tampilan)
# =============================================================================
INK, TEXT, MUTED = "#1C1917", "#44403C", "#78716C"
LINE, GRID, SURFACE = "#E7E5E4", "#EEEDEB", "#FFFFFF"
ACCENT = "#334155"          # slate — warna utama
POS, NEG, WARM = "#5F7A6B", "#B07A6F", "#B08D57"   # hijau/terakota/ochre yang diredam
FONT = "Source Sans Pro, -apple-system, Segoe UI, Roboto, sans-serif"

MODEL_COLORS = {
    "Naive (Baseline)": "#A8A29E",
    "Drift (Baseline)": "#B08D57",
    "ARIMA (log)": "#334155",
    "ETS Holt (log)": "#5E8C88",
}

CSS = """
<style>
.stApp { background: var(--bg); }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }
footer { visibility: hidden; }

.app-eyebrow { font-size: .75rem; letter-spacing: .09em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.app-title { font-size: 2rem; font-weight: 700; color: var(--ink); line-height: 1.2; margin: .2rem 0 .4rem; }
.app-sub { color: var(--muted); font-size: 1rem; max-width: 780px; margin-bottom: 1.2rem; line-height: 1.5; }

.sec { margin: 1.7rem 0 .7rem; }
.sec-t { font-size: 1.2rem; font-weight: 650; color: var(--ink); }
.sec-d { color: var(--muted); font-size: .92rem; margin-top: .15rem; line-height: 1.5; }
.ctl-t { font-size: .75rem; letter-spacing: .07em; text-transform: uppercase; color: var(--muted); font-weight: 600; margin-bottom: .2rem; }

.kpi { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px;
       min-height: 98px; margin-bottom: .5rem; }
.kpi.best { border-color: var(--accent); box-shadow: inset 3px 0 0 var(--accent); }
.kpi-l { font-size: .78rem; color: var(--muted); font-weight: 600; letter-spacing: .01em; }
.kpi-i { color: #A8A29E; font-size: .8rem; cursor: help; }
.kpi-v { font-size: 1.5rem; font-weight: 700; color: var(--ink); line-height: 1.25; margin-top: 4px; word-break: break-word; }
.kpi-s { font-size: .8rem; color: var(--muted); margin-top: 2px; line-height: 1.4; }

.note { border: 1px solid var(--line); border-left: 3px solid var(--accent); background: var(--surface);
        border-radius: 10px; padding: 12px 16px; color: var(--text); font-size: .93rem; line-height: 1.6; margin: .6rem 0; }
.note.ok { border-left-color: #5F7A6B; }
.note.warn { border-left-color: #B08D57; }
.note b { color: var(--ink); }
.note-t { font-weight: 650; color: var(--ink); margin-bottom: 2px; }

.pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600; white-space: nowrap; }
.pill.ok { background: #E8EEEA; color: #3F5E4E; }
.pill.warn { background: #F3ECE0; color: #7A5A22; }
.pill.neutral { background: #EEEDEB; color: #57534E; }

button[data-baseweb="tab"] { font-weight: 600; }
[data-baseweb="tab-list"] { gap: .35rem; border-bottom: 1px solid var(--line); }
[data-testid="stExpander"] details { border-radius: 12px; border-color: var(--line); background: var(--surface); }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
.stDownloadButton button { border-radius: 10px; font-weight: 600; }
</style>
"""
CSS_ROOT = (f"<style>:root{{--bg:#FAFAF9;--surface:{SURFACE};--line:{LINE};--ink:{INK};--text:{TEXT};"
            f"--muted:{MUTED};--accent:{ACCENT};}}</style>")
st.markdown(CSS_ROOT + CSS, unsafe_allow_html=True)


# =============================================================================
# UTILITAS FORMAT & KOMPONEN UI
# =============================================================================
def idn(x: float, d: int = 2) -> str:
    """Format angka gaya Indonesia: 1.234,56"""
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x: float, d: int = 1) -> str:
    """Persentase bertanda gaya Indonesia: +12,3%"""
    return f"{x:+.{d}f}%".replace(".", ",")


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _inline(text: str) -> str:
    """Markdown ringan (**tebal**, *miring*, `kode`) -> HTML, untuk komponen kustom."""
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    t = re.sub(r"(?<![\*\w])\*(?!\*)(.+?)(?<!\*)\*(?![\*\w])", r"<i>\1</i>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)


def section(title: str, desc: str = "") -> None:
    d = f"<div class='sec-d'>{_inline(desc)}</div>" if desc else ""
    st.markdown(f"<div class='sec'><div class='sec-t'>{title}</div>{d}</div>", unsafe_allow_html=True)


def control_label(text: str = "Pengaturan") -> None:
    st.markdown(f"<div class='ctl-t'>{text}</div>", unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = "", tip: str = "", cls: str = "") -> None:
    """Kartu indikator. `col` boleh `st` atau kolom hasil st.columns."""
    tip_attr = f' title="{html.escape(tip, quote=True)}"' if tip else ""
    info = " <span class='kpi-i'>ⓘ</span>" if tip else ""
    col.markdown(f"<div class='kpi {cls}'{tip_attr}><div class='kpi-l'>{label}{info}</div>"
                 f"<div class='kpi-v'>{value}</div><div class='kpi-s'>{sub}</div></div>", unsafe_allow_html=True)


def note(text: str, kind: str = "info", title: str = "") -> None:
    """Kotak catatan netral. kind: info | ok | warn."""
    t = f"<div class='note-t'>{title}</div>" if title else ""
    st.markdown(f"<div class='note {kind}'>{t}{_inline(text)}</div>", unsafe_allow_html=True)


def pill(text: str, kind: str = "neutral") -> str:
    return f"<span class='pill {kind}'>{text}</span>"


def show_fig(fig: go.Figure) -> None:
    """Tampilkan grafik di dalam kartu bergaris, tanpa tema bawaan Streamlit agar palet netral terjaga."""
    with st.container(border=True):
        st.plotly_chart(fig, theme=None, config={"displaylogo": False, "responsive": True})


def style_fig(fig: go.Figure, height: int = 420, title: str | None = None, date_x: bool = True) -> go.Figure:
    fig.update_layout(
        template="none", height=height,
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15, color=INK)) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12.5, color=TEXT),
        margin=dict(l=8, r=8, t=64 if title else 36, b=8),
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=LINE, font=dict(color=INK)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, ticks="outside", tickcolor=LINE,
                     **(dict(tickformat="%Y", hoverformat="%Y") if date_x else {}))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, showline=False, ticks="")
    for a in fig.layout.annotations:           # judul subplot (yang memakai koordinat 'paper')
        if a.xref == "paper":
            a.update(font=dict(size=13, color=TEXT))
    return fig


def vline(fig: go.Figure, x, text: str | None = None, row: int | None = None, col: int | None = None):
    """Garis vertikal aman untuk sumbu tanggal (tanpa add_vline)."""
    kw = dict(row=row, col=col) if row else {}
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="y domain" if row else "paper",
                  line=dict(color=MUTED, dash="dot", width=1), **kw)
    if text:
        fig.add_annotation(x=x, y=1, yref="y domain" if row else "paper", text=text, showarrow=False,
                           yanchor="bottom", font=dict(color=MUTED, size=11), **kw)


def shade(fig: go.Figure, x0, x1, text: str | None = None):
    """Blok latar tipis untuk menandai periode (test / ramalan)."""
    fig.add_shape(type="rect", x0=x0, x1=x1, y0=0, y1=1, yref="paper", fillcolor=rgba(INK, 0.045),
                  line=dict(width=0), layer="below")
    if text:
        fig.add_annotation(x=x1, y=1, yref="paper", text=text, showarrow=False, xanchor="right",
                           yanchor="bottom", font=dict(color=MUTED, size=11))


# =============================================================================
# DATA
# =============================================================================
def load_data():
    """Muat CSV processed -> deret tahunan penuh (sama dengan notebook bagian 2 & 1)."""
    df = pd.read_csv(PROCESSED_CSV, parse_dates=["Tanggal"])
    ts = df.set_index("Tanggal")[TARGET].rename(TARGET)
    full_idx = pd.date_range(ts.index.min(), ts.index.max(), freq=FREQ)
    ts = ts.sort_index().reindex(full_idx)
    ts.index.name = "Tanggal"
    n_missing = int(ts.isna().sum())
    if n_missing > 0:
        ts = ts.interpolate(method="time", limit_direction="both")
    ts.index.freq = FREQ
    return df, ts, n_missing


# =============================================================================
# METRIK & MODEL (salinan logika notebook)
# =============================================================================
def mae(y, f):   return float(np.mean(np.abs(y - f)))
def rmse(y, f):  return float(np.sqrt(np.mean((y - f) ** 2)))
def mape(y, f):  return float(np.mean(np.abs((y - f) / y)) * 100)
def smape(y, f): return float(np.mean(2 * np.abs(y - f) / (np.abs(y) + np.abs(f))) * 100)


def all_metrics(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return {"MAE": mae(y, f), "RMSE": rmse(y, f), "MAPE": mape(y, f), "sMAPE": smape(y, f)}


def fwd(x):
    return np.log(x) if USE_LOG else x


def inv(x):
    return np.exp(x) if USE_LOG else x


def _future_index(y, h):
    return pd.date_range(y.index[-1] + pd.offsets.YearBegin(1), periods=h, freq=FREQ)


def fit_naive(y, h):
    d = y.diff().dropna()
    sigma = d.std(ddof=1)
    steps = np.arange(1, h + 1)
    mean = np.repeat(y.iloc[-1], h)
    se = sigma * np.sqrt(steps)
    idx = _future_index(y, h)
    return dict(mean=pd.Series(mean, idx), lower=pd.Series(mean - Z * se, idx),
                upper=pd.Series(mean + Z * se, idx), resid=d, info="Random walk tanpa drift")


def fit_drift(y, h):
    T = len(y)
    drift = (y.iloc[-1] - y.iloc[0]) / (T - 1)
    d = y.diff().dropna()
    resid = d - drift
    sigma = np.sqrt((resid ** 2).sum() / (T - 2))
    steps = np.arange(1, h + 1)
    mean = y.iloc[-1] + steps * drift
    se = sigma * np.sqrt(steps * (1 + steps / (T - 1)))
    idx = _future_index(y, h)
    return dict(mean=pd.Series(mean, idx), lower=pd.Series(mean - Z * se, idx),
                upper=pd.Series(mean + Z * se, idx), resid=resid,
                info=f"Drift = {drift:.1f} {UNIT}/tahun")


def fit_arima(y, h):
    ylog = fwd(y)
    best = None
    for p in range(MAX_P + 1):
        for q in range(MAX_Q + 1):
            try:
                res = ARIMA(ylog, order=(p, 1, q), trend="t").fit()
            except Exception:
                continue
            if not np.isfinite(res.aicc):
                continue
            if best is None or res.aicc < best[0]:
                best = (res.aicc, (p, 1, q), res)
    if best is None:
        raise RuntimeError("Tidak ada ARIMA yang berhasil di-fit")
    aicc, order, res = best
    sf = res.get_forecast(h).summary_frame(alpha=ALPHA)
    idx = _future_index(y, h)
    return dict(mean=pd.Series(inv(sf["mean"].values), idx),
                lower=pd.Series(inv(sf["mean_ci_lower"].values), idx),
                upper=pd.Series(inv(sf["mean_ci_upper"].values), idx),
                resid=res.resid.iloc[1:],
                info=f"ARIMA{order} + drift, AICc={aicc:.2f}",
                order=order, n_params=order[0] + order[2], aicc=float(aicc))


def fit_ets(y, h):
    ylog = fwd(y)
    best = None
    for damped in (False, True):
        try:
            res = ETSModel(ylog, error="add", trend="add", damped_trend=damped).fit(disp=False)
        except Exception:
            continue
        if best is None or res.aicc < best[0]:
            best = (res.aicc, damped, res)
    aicc, damped, res = best
    pred = res.get_prediction(start=len(ylog), end=len(ylog) + h - 1).summary_frame(alpha=ALPHA)
    idx = _future_index(y, h)
    return dict(mean=pd.Series(inv(pred["mean"].values), idx),
                lower=pd.Series(inv(pred["pi_lower"].values), idx),
                upper=pd.Series(inv(pred["pi_upper"].values), idx),
                resid=res.resid,
                info=f"ETS(A,{'Ad' if damped else 'A'},N), AICc={aicc:.2f}",
                n_params=0)


MODELS = {
    "Naive (Baseline)": fit_naive,
    "Drift (Baseline)": fit_drift,
    "ARIMA (log)": fit_arima,
    "ETS Holt (log)": fit_ets,
}


# =============================================================================
# KOMPUTASI BER-CACHE
# =============================================================================
@st.cache_data(show_spinner="Menjalankan evaluasi model (sekali saja, lalu di-cache)…")
def run_evaluation(ts: pd.Series) -> dict:
    """Preprocessing cek log + evaluasi test set + rolling-origin (notebook bagian 1, 4, 5)."""
    train_level = ts.iloc[:-TEST_SIZE]
    d_lvl, d_log = train_level.diff().dropna(), np.log(train_level).diff().dropna()
    h1 = len(d_lvl) // 2
    ratio_lvl = d_lvl.iloc[h1:].std() / d_lvl.iloc[:h1].std()
    ratio_log = d_log.iloc[h1:].std() / d_log.iloc[:h1].std()

    train, test = ts.iloc[:-TEST_SIZE], ts.iloc[-TEST_SIZE:]
    fits_train, rows = {}, []
    test_pred = pd.DataFrame(index=test.index)
    test_pred["Aktual"] = test
    for name, fn in MODELS.items():
        out = fn(train, len(test))
        fits_train[name] = out
        test_pred[name] = out["mean"].values
        test_pred[f"{name}__lower"] = out["lower"].values
        test_pred[f"{name}__upper"] = out["upper"].values
        rows.append({"Model": name, **all_metrics(test.values, out["mean"].values), "Keterangan": out["info"]})
    metrics = pd.DataFrame(rows).set_index("Model").sort_values(SELECT_METRIC)
    best_name = metrics.index[0]

    ro_actual, ro_pred = [], {m: [] for m in MODELS}
    for end in range(ROLLING_MIN_TRAIN, len(ts)):
        tr = ts.iloc[:end]
        ro_actual.append(ts.iloc[end])
        for name, fn in MODELS.items():
            ro_pred[name].append(float(fn(tr, 1)["mean"].iloc[0]))
    ro_metrics = (pd.DataFrame([{"Model": m, **all_metrics(ro_actual, ro_pred[m])} for m in MODELS])
                  .set_index("Model").sort_values(SELECT_METRIC))

    return dict(train=train, test=test, test_pred=test_pred, metrics=metrics, ro_metrics=ro_metrics,
                best_name=best_name, fits_train=fits_train, ratio_lvl=float(ratio_lvl),
                ratio_log=float(ratio_log), n_ro=len(ro_actual))


@st.cache_data(show_spinner=False)
def fit_model(name: str, h: int, ts: pd.Series) -> dict:
    return MODELS[name](ts, h)


def run_stationarity_tests(series, name, adf_reg="ct", kpss_reg="ct", alpha=0.05):
    """Salinan notebook bagian 7 (tanpa print)."""
    s = series.dropna()
    n = len(s)
    ntrend = {"n": 0, "c": 1, "ct": 2, "ctt": 3}[adf_reg]
    maxlag = max(0, min(int(np.floor(12 * (n / 100) ** 0.25)), (n - 1) // 2 - ntrend - 2))
    adf_stat, adf_p, *_ = adfuller(s, maxlag=maxlag, regression=adf_reg, autolag="AIC")
    kpss_stat, kpss_p, *_ = kpss(s, regression=kpss_reg, nlags="auto")
    adf_ok, kpss_ok = adf_p < alpha, kpss_p >= alpha
    if adf_ok and kpss_ok:
        verdict = "STASIONER (kedua uji sepakat)."
    elif not adf_ok and not kpss_ok:
        verdict = "TIDAK STASIONER (kedua uji sepakat) -> perlu differencing/transformasi."
    elif adf_ok and not kpss_ok:
        verdict = "Ambigu: ADF stasioner, KPSS tidak -> kemungkinan *difference-stationary*; coba differencing."
    else:
        verdict = "Ambigu: KPSS stasioner, ADF tidak -> kemungkinan *trend-stationary*; coba detrending."
    return {"series": name, "ADF_stat": adf_stat, "ADF_p": adf_p,
            "KPSS_stat": kpss_stat, "KPSS_p": kpss_p, "Kesimpulan": verdict}


@st.cache_data(show_spinner=False)
def stationarity_table(ts: pd.Series) -> pd.DataFrame:
    res = [
        run_stationarity_tests(ts, "Level — tanpa trend deterministik", adf_reg="c", kpss_reg="c"),
        run_stationarity_tests(ts, "Level — dengan trend deterministik"),
        run_stationarity_tests(np.log(ts), "Log(Level)"),
        run_stationarity_tests(ts.diff(), "Diff ke-1 (d=1)", adf_reg="c", kpss_reg="c"),
        run_stationarity_tests(np.log(ts).diff(), "Diff ke-1 dari Log (≈ growth rate)", adf_reg="c", kpss_reg="c"),
    ]
    out = pd.DataFrame(res).set_index("series")
    cols = ["ADF_stat", "ADF_p", "KPSS_stat", "KPSS_p"]
    out[cols] = out[cols].round(4)
    return out


@st.cache_data(show_spinner=False)
def decomposition(ts: pd.Series, stl_period: int):
    stl = STL(ts, period=stl_period, robust=True).fit()
    ft = max(0, 1 - stl.resid.var() / (stl.trend + stl.resid).var())
    fs = max(0, 1 - stl.resid.var() / (stl.seasonal + stl.resid).var())
    cycle, trend_hp = hpfilter(ts, lamb=HP_LAMBDA)
    return stl.observed, stl.trend, stl.seasonal, stl.resid, ft, fs, cycle, trend_hp


def residual_tests(resid: pd.Series, model_df: int) -> dict:
    """Ljung-Box & Shapiro-Wilk seperti notebook bagian 6 (+ ARCH-LM & rasio varians sebagai tambahan)."""
    lb_lag = max(model_df + 2, min(5, len(resid) // 3))
    lb = acorr_ljungbox(resid, lags=[lb_lag], model_df=model_df, return_df=True)
    sw_stat, sw_p = stats.shapiro(resid)
    half = len(resid) // 2
    try:
        arch_p = float(het_arch(resid, nlags=1)[1])
    except Exception:
        arch_p = float("nan")
    return dict(lb_lag=int(lb_lag), model_df=int(model_df),
                lb_stat=float(lb["lb_stat"].iloc[0]), lb_p=float(lb["lb_pvalue"].iloc[0]),
                sw_stat=float(sw_stat), sw_p=float(sw_p),
                mean=float(resid.mean()), std=float(resid.std()),
                skew=float(stats.skew(resid)), kurt=float(stats.kurtosis(resid)),
                var_ratio=float(resid.iloc[half:].var() / resid.iloc[:half].var()),
                arch_p=arch_p)


@st.cache_data(show_spinner=False)
def arima_summary(ts: pd.Series, order: tuple) -> dict:
    """Refit ARIMA dengan orde terpilih untuk membaca koefisien (notebook hanya menyimpan orde)."""
    res = ARIMA(fwd(ts), order=order, trend="t").fit()
    labels = {}
    for k in res.params.index:
        if k == "x1":
            labels[k] = "drift (tren pada skala log)"
        elif k.startswith("ar.L"):
            labels[k] = f"φ{k[4:]} (AR{k[4:]})"
        elif k.startswith("ma.L"):
            labels[k] = f"θ{k[4:]} (MA{k[4:]})"
        elif k == "sigma2":
            labels[k] = "σ² (varians galat)"
        else:
            labels[k] = k
    table = pd.DataFrame({"Parameter": [labels[k] for k in res.params.index],
                          "Estimasi": res.params.values, "Std. Error": res.bse.values,
                          "p-value": res.pvalues.values})
    ma = [float(v) for k, v in res.params.items() if k.startswith("ma.")]
    return dict(table=table, drift=float(res.params.get("x1", np.nan)), ma=ma,
                aicc=float(res.aicc), sigma=float(np.sqrt(res.params["sigma2"])))


@st.cache_data(show_spinner=False)
def rw_drift_comparison(ts: pd.Series, h: int) -> dict:
    """ANALISIS TAMBAHAN (bukan bagian notebook): ARIMA(0,1,0)+drift pada log sebagai pembanding lebar interval."""
    res = ARIMA(fwd(ts), order=(0, 1, 0), trend="t").fit()
    sf = res.get_forecast(h).summary_frame(alpha=ALPHA)
    return dict(mean=inv(sf["mean"].values), lower=inv(sf["mean_ci_lower"].values),
                upper=inv(sf["mean_ci_upper"].values), aicc=float(res.aicc),
                sigma=float(np.sqrt(res.params["sigma2"])))


def forecast_frame(out: dict, name: str) -> pd.DataFrame:
    return pd.DataFrame({
        "Tanggal": out["mean"].index.strftime("%Y-%m-%d"),
        "Tahun": out["mean"].index.year,
        "Prediksi": out["mean"].values,
        "Lower_95": out["lower"].values,
        "Upper_95": out["upper"].values,
        "Model": name,
    })


# =============================================================================
# FIGUR
# =============================================================================
def fig_residual(resid: pd.Series, title: str) -> go.Figure:
    L = max(2, min(6, len(resid) // 2 - 1))
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.16, horizontal_spacing=0.1,
                        subplot_titles=("Residual terhadap Waktu", "Histogram Residual",
                                        "Q-Q Plot Residual", "ACF Residual"))
    fig.add_trace(go.Scatter(x=resid.index, y=resid.values, mode="lines+markers", name="Residual",
                             line=dict(color=ACCENT)), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color=NEG, row=1, col=1)

    nb = 8
    fig.add_trace(go.Histogram(x=resid.values, nbinsx=nb, marker_color=rgba(ACCENT, 0.45),
                               name="Histogram"), row=1, col=2)
    kde = stats.gaussian_kde(resid.values)
    xs = np.linspace(resid.min() - 0.5 * resid.std(), resid.max() + 0.5 * resid.std(), 200)
    binw = (resid.max() - resid.min()) / nb
    fig.add_trace(go.Scatter(x=xs, y=kde(xs) * len(resid) * binw, mode="lines", name="KDE",
                             line=dict(color=ACCENT)), row=1, col=2)

    (osm, osr), (slope, intercept, _) = stats.probplot(resid.values, dist="norm")
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Kuantil", marker=dict(color=ACCENT)),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=[osm.min(), osm.max()], y=[slope * osm.min() + intercept, slope * osm.max() + intercept],
                             mode="lines", name="Garis normal", line=dict(color=NEG, dash="dash")),
                  row=2, col=1)

    vals, ci = acf(resid.values, nlags=L, alpha=ALPHA, fft=False)
    lags = np.arange(1, L + 1)
    fig.add_trace(go.Bar(x=lags, y=vals[1:], name="ACF", marker_color=ACCENT), row=2, col=2)
    fig.add_trace(go.Scatter(x=lags, y=ci[1:, 1] - vals[1:], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"), row=2, col=2)
    fig.add_trace(go.Scatter(x=lags, y=ci[1:, 0] - vals[1:], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=rgba(ACCENT, 0.12), name="Pita 95%",
                             hoverinfo="skip"), row=2, col=2)
    fig.add_hline(y=0, line_color=MUTED, line_width=1, row=2, col=2)

    style_fig(fig, height=640, title=title, date_x=False)
    fig.update_xaxes(hoverformat="%Y", tickformat="%Y", row=1, col=1)
    fig.update_xaxes(title_text="Kuantil teoretis", row=2, col=1)
    fig.update_yaxes(title_text="Kuantil sampel", row=2, col=1)
    fig.update_xaxes(title_text="Lag", dtick=1, row=2, col=2)
    fig.update_layout(showlegend=False, bargap=0.1, hovermode="closest")
    return fig


# =============================================================================
# MUAT DATA & EVALUASI (sebelum tampilan, karena default model = model terbaik)
# =============================================================================
if not PROCESSED_CSV.exists():
    st.error(f"File data tidak ditemukan: `{PROCESSED_CSV}`. Letakkan `pajak_dalam_negeri.csv` di folder data/processed/.")
    st.stop()

df_raw, ts, n_missing = load_data()
ev = run_evaluation(ts)
best_name = ev["best_name"]
model_names = list(MODELS)
y_min, y_max = int(ts.index.year.min()), int(ts.index.year.max())
train, test = ev["train"], ev["test"]

# ramalan model terbaik (dipakai ringkasan di atas dan Tab 4; hasilnya di-cache)
final = fit_model(best_name, FORECAST_H, ts)
fc_best = forecast_frame(final, best_name)
mb = ev["metrics"].loc[best_name]
f0, fl = fc_best.iloc[0], fc_best.iloc[-1]
yoy_now = float(ts.pct_change().iloc[-1] * 100)


# =============================================================================
# SIDEBAR — INFORMASI (kontrol ada di dalam tiap tab, dekat grafiknya)
# =============================================================================
with st.sidebar:
    st.markdown("### Tentang dashboard")
    st.caption(f"Target: **{TARGET_LABEL}** (realisasi) · satuan **{UNIT}** · data tahunan {y_min}–{y_max}.")
    st.markdown(
        "**Cara memakai**\n\n"
        "1. **Ringkasan & EDA** — kenali pola data.\n"
        "2. **Model & Evaluasi** — lihat model mana yang paling akurat.\n"
        "3. **Peramalan** — pilih model dan horizon.\n"
        "4. **Kesimpulan** — keterbatasan dan cara membaca hasil.\n\n"
        "Pengaturan (slider, pilihan model) berada di bagian atas tiap tab."
    )
    with st.expander("Parameter tetap (dari notebook)"):
        st.markdown(
            f"- Train: {train.index[0].year}–{train.index[-1].year} (n={len(train)})\n"
            f"- Test: {test.index[0].year}–{test.index[-1].year} (n={len(test)})\n"
            f"- Transformasi: {'log' if USE_LOG else 'tanpa'}\n"
            f"- Interval kepercayaan: {int((1 - ALPHA) * 100)}%\n"
            f"- Kriteria model terbaik: {SELECT_METRIC}\n"
            f"- Grid ARIMA: p ≤ {MAX_P}, q ≤ {MAX_Q}, d = 1\n"
            f"- Rolling-origin: train awal {ROLLING_MIN_TRAIN} tahun\n"
            f"- Filter HP: λ = {HP_LAMBDA}"
        )

# =============================================================================
# HEADER + RINGKASAN CEPAT
# =============================================================================
st.markdown(
    "<div class='app-eyebrow'>Analisis deret waktu · Realisasi APBN</div>"
    f"<div class='app-title'>Peramalan {TARGET_LABEL}</div>"
    f"<div class='app-sub'>Dari eksplorasi data hingga ramalan {int(f0['Tahun'])}–{int(fl['Tahun'])} beserta "
    "ketidakpastiannya. Dashboard ini menjalankan ulang analisis notebook dengan parameter yang sama.</div>",
    unsafe_allow_html=True)

h = st.columns(4)
kpi(h[0], f"Realisasi {y_max}", idn(ts.iloc[-1], 1), f"{UNIT} · {pct(yoy_now)} dari {y_max - 1}")
kpi(h[1], "Model terbaik (test set)", best_name, f"RMSE {mb['RMSE']:.1f} · MAPE {mb['MAPE']:.1f}%", cls="best",
    tip=f"Dipilih berdasarkan {SELECT_METRIC} terendah pada test set {test.index[0].year}–{test.index[-1].year}.")
kpi(h[2], f"Prediksi {int(f0['Tahun'])}", idn(f0["Prediksi"], 1),
    f"{UNIT} · rentang 95%: {idn(f0['Lower_95'], 0)}–{idn(f0['Upper_95'], 0)}")
kpi(h[3], f"Prediksi {int(fl['Tahun'])}", idn(fl["Prediksi"], 1),
    f"{UNIT} · rentang 95%: {idn(fl['Lower_95'], 0)}–{idn(fl['Upper_95'], 0)}",
    tip="Semakin jauh horizon, semakin tidak pasti. Baca sebagai skenario, bukan angka pasti.")
note(f"Hanya **{len(ts)} observasi** tahunan, sehingga seluruh hasil bersifat **indikatif**. "
     "Gunakan ramalan untuk melihat arah dan rentang, bukan angka pasti.", "warn")

tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan & EDA", "Model & Evaluasi", "Peramalan", "Kesimpulan & Kritik"])

# =============================================================================
# TAB 1 — OVERVIEW & EDA
# =============================================================================
with tab1:
    section("Ringkasan masalah")
    st.markdown(
        f"Penerimaan **{TARGET_LABEL}** adalah komponen terbesar pendapatan negara. Proyek ini memodelkan realisasi "
        f"tahunannya ({y_min}–{y_max}, {UNIT}) untuk (1) memahami pola tren, varians, dan stasioneritasnya, "
        f"(2) membandingkan model peramalan, dan (3) meramalkan beberapa tahun ke depan beserta ketidakpastiannya.")

    with st.container(border=True):
        control_label("Pengaturan tampilan")
        ca, cb = st.columns(2)
        yr_range = ca.slider("Rentang tahun", y_min, y_max, (y_min, y_max))
        roll_window = cb.slider("Jendela rolling (tahun)", 2, 5, ROLL_WINDOW,
                                help="Notebook memakai 3 tahun. Makin besar, makin halus.")
    if yr_range[1] - yr_range[0] < 2:
        note("Pilih minimal 3 tahun; sementara memakai seluruh rentang.", "warn")
        yr_range = (y_min, y_max)

    # ---- data terfilter untuk KPI & grafik
    mask = (ts.index.year >= yr_range[0]) & (ts.index.year <= yr_range[1])
    view = ts[mask]
    section(f"Indikator utama · {yr_range[0]}–{yr_range[1]}")
    k = st.columns(5)
    kpi(k[0], "Jumlah observasi", f"{len(view)}", "tahun")
    kpi(k[1], "Rata-rata", idn(view.mean()), UNIT)
    kpi(k[2], "Minimum", idn(view.min()), f"{UNIT} · {view.idxmin().year}")
    kpi(k[3], "Maksimum", idn(view.max()), f"{UNIT} · {view.idxmax().year}")
    kpi(k[4], "Periode", f"{view.index.min().year}–{view.index.max().year}", "rentang terpilih")

    # ---- grafik time series + rolling
    section("Tren dan fluktuasi",
            "Garis merah putus-putus = rata-rata bergerak; pita = ± 1 simpangan baku bergerak. "
            "Pita yang melebar berarti fluktuasi makin besar.")
    roll_m = ts.rolling(roll_window, center=True, min_periods=2).mean()
    roll_s = ts.rolling(roll_window, center=True, min_periods=2).std()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.1,
                        subplot_titles=(f"{TARGET_LABEL} — Level dan Rolling Mean",
                                        f"Rolling Standard Deviation (window = {roll_window} th)"))
    fig.add_trace(go.Scatter(x=view.index, y=view.values, mode="lines+markers", name="Realisasi",
                             line=dict(color=INK, width=2.5), marker=dict(size=6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=roll_m[mask] + roll_s[mask], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=roll_m[mask] - roll_s[mask], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=rgba(ACCENT, 0.12), name="± 1 rolling std",
                             hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=roll_m[mask], mode="lines", name=f"Rolling mean ({roll_window} th)",
                             line=dict(color=ACCENT, dash="dash", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=roll_s[mask], mode="lines+markers", name="Rolling std",
                             line=dict(color=WARM)), row=2, col=1)
    if yr_range[0] <= 2020 <= yr_range[1]:
        vline(fig, "2020-01-01", "2020", row=1, col=1)
    fig.update_yaxes(title_text=UNIT, row=1, col=1)
    fig.update_yaxes(title_text=f"Std ({UNIT})", row=2, col=1)
    style_fig(fig, height=620)
    show_fig(fig)

    half = len(ts) // 2
    c1, c2, c3 = st.columns(3)
    kpi(c1, "Std paruh awal", idn(ts.iloc[:half].std()), f"{ts.index[0].year}–{ts.index[half - 1].year}")
    kpi(c2, "Std paruh akhir", idn(ts.iloc[half:].std()), f"{ts.index[half].year}–{ts.index[-1].year}")
    kpi(c3, "Rasio std diff paruh akhir/awal (train)", f"{ev['ratio_log']:.2f}",
        f"log · pada level: {ev['ratio_lvl']:.2f}",
        tip="Lebih dekat ke 1 = varians lebih stabil → alasan memakai transformasi log.")

    # ---- YoY
    section("Pertumbuhan tahunan", "Hijau = naik, terakota = turun dibanding tahun sebelumnya.")
    yoy = ts.pct_change() * 100
    yoy_v = yoy[mask].dropna()
    fig_y = go.Figure(go.Bar(x=yoy_v.index.year, y=yoy_v.values,
                             marker_color=np.where(yoy_v.values >= 0, POS, NEG),
                             hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
    fig_y.add_hline(y=0, line_color=MUTED, line_width=1)
    fig_y.update_yaxes(title_text="YoY (%)")
    style_fig(fig_y, height=320, date_x=False)
    fig_y.update_layout(hovermode="closest", bargap=0.35)
    show_fig(fig_y)

    # ---- Dekomposisi
    section("Dekomposisi tren & musiman")
    note("Data **tahunan** tidak memiliki pola musiman kalender. STL dijalankan secara eksploratif "
         "(komponen seasonal hanya indikatif); pemisahan **tren vs siklus** yang lebih tepat memakai filter Hodrick–Prescott.")
    with st.container(border=True):
        control_label("Pengaturan dekomposisi")
        stl_period = st.slider("Periode STL (tahun)", 2, 5, STL_PERIOD,
                               help="Notebook memakai 3 (eksploratif; data tahunan tidak punya musiman kalender). "
                                    "Hanya memengaruhi tab STL.")
    obs, trend, seas, resd, ft, fs, cycle, trend_hp = decomposition(ts, stl_period)

    sub_hp, sub_stl = st.tabs(["Filter Hodrick–Prescott", "Dekomposisi STL"])
    with sub_hp:
        fig_h = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.1,
                              subplot_titles=("Hodrick–Prescott: Trend", "Komponen Cycle / Residual (HP)"))
        fig_h.add_trace(go.Scatter(x=ts.index, y=ts.values, mode="lines+markers", name="Observasi",
                                   line=dict(color=INK)), row=1, col=1)
        fig_h.add_trace(go.Scatter(x=trend_hp.index, y=trend_hp.values, mode="lines", name="Trend (HP)",
                                   line=dict(color=ACCENT, width=3)), row=1, col=1)
        fig_h.add_trace(go.Bar(x=cycle.index, y=cycle.values, name="Cycle",
                               marker_color=np.where(cycle.values >= 0, POS, NEG)), row=2, col=1)
        fig_h.update_yaxes(title_text=UNIT, row=1, col=1)
        fig_h.update_yaxes(title_text=UNIT, row=2, col=1)
        style_fig(fig_h, height=520)
        show_fig(fig_h)
    with sub_stl:
        fig_s = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                              subplot_titles=("Observasi", "Trend", "Seasonal", "Residual"))
        fig_s.add_trace(go.Scatter(x=obs.index, y=obs.values, mode="lines+markers", line=dict(color=INK)), row=1, col=1)
        fig_s.add_trace(go.Scatter(x=trend.index, y=trend.values, mode="lines", line=dict(color=ACCENT)), row=2, col=1)
        fig_s.add_trace(go.Scatter(x=seas.index, y=seas.values, mode="lines+markers", line=dict(color=MODEL_COLORS["ETS Holt (log)"])),
                        row=3, col=1)
        fig_s.add_trace(go.Bar(x=resd.index, y=resd.values, marker_color="#A8A29E"), row=4, col=1)
        style_fig(fig_s, height=680, title=f"STL Decomposition (period = {stl_period} tahun, robust)")
        fig_s.update_layout(showlegend=False)
        show_fig(fig_s)
        s1, s2 = st.columns(2)
        kpi(s1, "Strength of Trend", f"{ft:.3f}", "mendekati 1 = tren sangat dominan")
        kpi(s2, "Strength of Seasonal", f"{fs:.3f}", "mendekati 0 = tidak ada musiman berarti")

    # ---- Detail EDA
    section("Detail EDA", "Tabel dan uji pendukung. Buka bila perlu.")
    with st.expander("Metadata sumber data"):
        meta = pd.DataFrame({
            "Atribut": ["Sumber", "Sheet", "Baris target", "Variabel", "Satuan asli → dipakai", "Frekuensi",
                        "Periode", "Jumlah observasi"],
            "Keterangan": ["Tabel Pendapatan Pemerintah (TABEL4_1.xls)", "4.1",
                           "Blok Realisasi, nomor urut 32 (label muncul juga di blok APBN, dipilih berdasarkan posisi blok)",
                           TARGET_LABEL, f"Miliar Rp → {UNIT} (÷ 1.000)", "Tahunan (YS)",
                           f"{y_min}–{y_max}", str(len(ts))],
        })
        st.dataframe(meta, hide_index=True)

    with st.expander("Statistik deskriptif"):
        desc = view.describe(percentiles=[0.25, 0.5, 0.75])
        summary = pd.Series({
            "Count": desc["count"], "Mean": desc["mean"], "Median": desc["50%"], "Std": desc["std"],
            "Min": desc["min"], "Q1 (25%)": desc["25%"], "Q3 (75%)": desc["75%"], "Max": desc["max"],
            "Skewness": view.skew(), "Kurtosis (excess)": view.kurt(),
            "CV (%)": desc["std"] / desc["mean"] * 100,
        }, name=f"{TARGET} ({UNIT})").round(3)
        st.dataframe(summary.to_frame())
        st.caption("Mengikuti rentang tahun yang dipilih; pada rentang penuh sama dengan notebook bagian 3.")

    with st.expander("Kualitas data & outlier"):
        dup = int(df_raw["Tanggal"].duplicated(keep=False).sum())
        full_idx = pd.date_range(df_raw["Tanggal"].min(), df_raw["Tanggal"].max(), freq=FREQ)
        gaps = [d.year for d in full_idx.difference(pd.DatetimeIndex(df_raw["Tanggal"]))]
        st.dataframe(pd.DataFrame({
            "Pemeriksaan": ["Missing value pada target", "Timestamp duplikat", "Tahun hilang (gap)", "Index monoton naik"],
            "Hasil": [str(n_missing), str(dup), ", ".join(map(str, gaps)) or "tidak ada (lengkap)",
                      str(bool(df_raw["Tanggal"].is_monotonic_increasing))]}), hide_index=True)

        q1, q3 = ts.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        zs = pd.Series(stats.zscore(ts, nan_policy="omit"), index=ts.index)
        r_mean = ts.shift(1).rolling(OUTLIER_W, min_periods=3).mean()
        r_std = ts.shift(1).rolling(OUTLIER_W, min_periods=3).std()
        rz = (ts - r_mean) / r_std
        out_tbl = pd.DataFrame({
            "Tahun": ts.index.year, TARGET: ts.round(2).values, "Z_score": zs.round(2).values,
            f"Rolling_Z (W={OUTLIER_W})": rz.round(2).values,
            "Outlier_IQR": ((ts < lo) | (ts > hi)).values,
            "Outlier_Z>2.5": (zs.abs() > 2.5).values,
            "Outlier_RollZ>2.5": (rz.abs() > 2.5).values,
        })
        st.dataframe(out_tbl, hide_index=True)
        flag = out_tbl.filter(like="Outlier").any(axis=1)
        st.write(f"Batas IQR: [{lo:.2f}, {hi:.2f}] {UNIT} · Tahun terindikasi outlier: "
                 f"**{', '.join(map(str, out_tbl.loc[flag, 'Tahun'])) or 'tidak ada'}**")
        st.caption("Pada data pendek yang bertren naik, rolling Z menandai tahun dengan lonjakan pertumbuhan. "
                   "Itu perubahan nyata (pemulihan pasca-pandemi/lonjakan komoditas), sehingga tidak dihapus.")

    with st.expander("Uji stasioneritas (ADF & KPSS)"):
        st.dataframe(stationarity_table(ts))
        st.caption("ADF: H0 = unit root (p < 0,05 → stasioner). KPSS: H0 = stasioner (p < 0,05 → tidak stasioner). "
                   "Dengan n = 18 daya uji rendah; hasil adalah indikasi.")

    with st.expander("Temuan EDA → keputusan pemodelan", expanded=True):
        st.markdown(
            "| Temuan EDA | Keputusan |\n|---|---|\n"
            "| Data tahunan, 18 observasi, tanpa missing/duplikat/gap | Interpolasi time-aware disiapkan sebagai pengaman, tidak aktif |\n"
            "| Tidak ada musiman (Strength of Seasonal = 0) | Baseline = Naive + Drift; Holt-Winters musiman & Prophet tidak dipakai |\n"
            "| Trend dominan (Strength of Trend ≈ 0,93), level tidak stasioner | Model dengan d = 1 (ARIMA) atau trend (ETS) |\n"
            "| Varians membesar (std paruh awal 247 → akhir 373) | Transformasi log |\n"
            "| Outlier hanya ditandai rolling Z (2011, 2018, 2022) | Tidak dihapus: perubahan nyata |\n"
            "| n kecil, guncangan 2020 | Test set pendek + validasi rolling-origin |")

# =============================================================================
# TAB 2 — MODELING & EVALUASI
# =============================================================================
with tab2:
    section("Model mana yang paling akurat?",
            f"Train **{train.index[0].year}–{train.index[-1].year}** (n={len(train)}) · "
            f"Test **{test.index[0].year}–{test.index[-1].year}** (n={len(test)}) · "
            f"satu kali multi-step forecast dari akhir train · urut berdasarkan **{SELECT_METRIC}** (makin kecil makin baik).")
    met = ev["metrics"].copy()
    lb = st.columns(len(met))
    for i, (name, row) in enumerate(met.iterrows()):
        kpi(lb[i], f"#{i + 1} · {name}", f"{SELECT_METRIC} {row[SELECT_METRIC]:.1f}",
            f"MAPE {row['MAPE']:.1f}% · MAE {row['MAE']:.1f}", cls="best" if i == 0 else "")
    note(f"Model terbaik menurut {SELECT_METRIC}: **{best_name}** ({met.loc[best_name, 'Keterangan']}).", "ok")
    with st.expander("Tabel metrik lengkap (MAE, RMSE, MAPE, sMAPE)"):
        st.dataframe(met.round(3))

    # ---- pengaturan grafik & diagnostik
    with st.container(border=True):
        control_label("Pengaturan grafik & diagnostik")
        sa, sb, sc = st.columns([2, 1.3, 1.1])
        plot_models = sa.multiselect("Model pada grafik", model_names, default=model_names)
        diag_model = sb.selectbox("Model yang disorot", model_names, index=model_names.index(best_name),
                                  help="Dipakai untuk interval 95% pada grafik dan untuk diagnostik residual. "
                                       "Default = model terbaik menurut RMSE di test set.")
        sc.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        show_test_ci = sc.toggle("Interval 95%", value=False, help="Tampilkan interval 95% untuk model yang disorot.")

    section("Aktual vs prediksi pada test set")
    tp = ev["test_pred"]
    fig_t = go.Figure()
    shade(fig_t, str(train.index[-1].date()), str(test.index[-1].date()), "periode test")
    fig_t.add_trace(go.Scatter(x=ts.index, y=ts.values, mode="lines+markers", name="Aktual",
                               line=dict(color=INK, width=2.5), marker=dict(color=INK, size=6)))
    for name in plot_models:
        fig_t.add_trace(go.Scatter(x=test.index, y=tp[name], mode="lines+markers", name=name,
                                   line=dict(color=MODEL_COLORS[name], dash="dash")))
    if show_test_ci:
        fig_t.add_trace(go.Scatter(x=test.index, y=tp[f"{diag_model}__upper"], mode="lines",
                                   line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig_t.add_trace(go.Scatter(x=test.index, y=tp[f"{diag_model}__lower"], mode="lines", line=dict(width=0),
                                   fill="tonexty", fillcolor=rgba(MODEL_COLORS[diag_model], 0.15),
                                   name=f"Interval 95% — {diag_model}", hoverinfo="skip"))
    vline(fig_t, str(train.index[-1].date()), "akhir train")
    fig_t.update_yaxes(title_text=UNIT)
    style_fig(fig_t, height=460)
    show_fig(fig_t)
    with st.expander("Tabel prediksi test set"):
        st.dataframe(tp[["Aktual"] + model_names].round(2).rename_axis("Tanggal").reset_index()
                     .assign(Tanggal=lambda d: d["Tanggal"].dt.year).rename(columns={"Tanggal": "Tahun"}),
                     hide_index=True)

    section("Pengecekan ketahanan: rolling-origin",
            f"Setiap tahun diramalkan 1 langkah ke depan dengan data sampai tahun sebelumnya (expanding window, "
            f"n uji = {ev['n_ro']}, {ts.index[ROLLING_MIN_TRAIN].year}–{ts.index[-1].year}).")
    ro = ev["ro_metrics"]
    st.dataframe(ro.round(3))
    if ro.index[0] != best_name:
        note(f"Ranking rolling-origin (**{ro.index[0]}**) berbeda dari test set (**{best_name}**): "
             "pemilihan model sensitif terhadap periode evaluasi.", "warn")

    section(f"Diagnostik residual — {diag_model}",
            "Residual yang baik tampak acak, tanpa pola, dan mendekati normal.")
    diag_fit = fit_model(diag_model, FORECAST_H, ts)         # refit seluruh data (DIAG_ON = "full")
    resid = diag_fit["resid"].dropna()
    scale_note = "skala log" if (USE_LOG and diag_model in ("ARIMA (log)", "ETS Holt (log)")) else f"skala asli ({UNIT})"
    rt = residual_tests(resid, int(diag_fit.get("n_params", 0)))
    show_fig(fig_residual(resid, f"Diagnostik Residual — {diag_model} (refit seluruh data, {scale_note})"))

    t1, t2, t3 = st.columns(3)
    kpi(t1, f"Ljung-Box (lag={rt['lb_lag']}, df={rt['model_df']})", f"p = {rt['lb_p']:.4f}", f"Q = {rt['lb_stat']:.3f}",
        tip="Menguji autokorelasi sisa pada residual. p > 0,05 = tidak ada bukti autokorelasi.")
    kpi(t2, "Shapiro-Wilk", f"p = {rt['sw_p']:.4f}", f"W = {rt['sw_stat']:.3f}",
        tip="Menguji kenormalan residual. p > 0,05 = konsisten dengan normal.")
    kpi(t3, "Rata-rata residual", f"{rt['mean']:.4f}", f"std {rt['std']:.4f}")
    lb_ok, sw_ok = rt["lb_p"] > ALPHA, rt["sw_p"] > ALPHA
    note(
        f"{pill('Lolos' if lb_ok else 'Perlu perhatian', 'ok' if lb_ok else 'warn')} &nbsp;**Ljung-Box:** "
        f"{'residual white noise (gagal tolak H0)' if lb_ok else 'ADA autokorelasi tersisa (tolak H0)'}<br>"
        f"{pill('Lolos' if sw_ok else 'Perlu perhatian', 'ok' if sw_ok else 'warn')} &nbsp;**Shapiro-Wilk:** "
        f"{'residual konsisten dengan normal' if sw_ok else 'residual menyimpang dari normal'}"
        "<br><span style='color:#78716C'>Dengan n residual yang kecil, kekuatan uji rendah; "
        "'gagal tolak' bukan bukti kuat white noise.</span>")

# =============================================================================
# TAB 3 — INTERACTIVE FORECASTING
# =============================================================================
with tab3:
    section("Peramalan interaktif", "Pilih model dan horizon, lalu baca rentang ketidakpastiannya.")
    with st.container(border=True):
        control_label("Pengaturan peramalan")
        fa, fb, fc_ = st.columns([1.3, 1.7, 1.1])
        fc_model = fa.selectbox("Model peramalan", model_names, index=model_names.index(best_name),
                                help="Default = model terbaik.")
        fc_h = fb.slider("Horizon peramalan (tahun)", 3, MAX_H_SLIDER, FORECAST_H,
                         help="Data tahunan (n = 18): notebook membatasi horizon ke 5 tahun.")
        fc_.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        overlay_all = fc_.toggle("Bandingkan model lain", value=False,
                                 help="Tampilkan garis tengah model lain sebagai pembanding.")
    st.caption(f"Model di-fit ulang pada seluruh data ({y_min}–{y_max}), seperti langkah 7 notebook.")
    if fc_h > FORECAST_H:
        note(f"Horizon > {FORECAST_H} tahun dianggap tidak realistis untuk n = {len(ts)} (keputusan notebook). "
             "Interval 95% pada horizon jauh sangat tidak pasti dan dapat terlalu optimis (lihat tab Kesimpulan).", "warn")

    out = fit_model(fc_model, fc_h, ts)
    fc = forecast_frame(out, fc_model)
    color = MODEL_COLORS[fc_model]

    last = fc.iloc[-1]
    m1, m2, m3 = st.columns(3)
    kpi(m1, f"Prediksi {int(last['Tahun'])}", idn(last["Prediksi"]), UNIT)
    kpi(m2, "Interval 95%", f"{idn(last['Lower_95'], 0)} – {idn(last['Upper_95'], 0)}", UNIT)
    kpi(m3, "Lebar interval relatif", f"{(last['Upper_95'] - last['Lower_95']) / last['Prediksi'] * 100:.1f}%".replace(".", ","),
        "makin lebar = makin tidak pasti", tip="(Batas atas − batas bawah) ÷ prediksi pada tahun terakhir horizon.")

    fig_f = go.Figure()
    fdates = pd.to_datetime(fc["Tanggal"])
    shade(fig_f, str(ts.index[-1].date()), str(fdates.iloc[-1].date()), "periode ramalan")
    fig_f.add_trace(go.Scatter(x=ts.index, y=ts.values, mode="lines+markers", name="Aktual",
                               line=dict(color=INK, width=2.5), marker=dict(color=INK, size=6)))
    fig_f.add_trace(go.Scatter(x=fdates, y=fc["Upper_95"], mode="lines", line=dict(width=0),
                               showlegend=False, hoverinfo="skip"))
    fig_f.add_trace(go.Scatter(x=fdates, y=fc["Lower_95"], mode="lines", line=dict(width=0), fill="tonexty",
                               fillcolor=rgba(color, 0.18), name="Interval 95%", hoverinfo="skip"))
    fig_f.add_trace(go.Scatter(x=fdates, y=fc["Prediksi"], mode="lines+markers", name=f"Prediksi ({fc_model})",
                               line=dict(color=color, dash="dash"),
                               customdata=np.stack([fc["Lower_95"], fc["Upper_95"]], axis=-1),
                               hovertemplate="%{y:,.1f} [%{customdata[0]:,.1f} – %{customdata[1]:,.1f}]<extra></extra>"))
    if overlay_all:
        for name in model_names:
            if name == fc_model:
                continue
            o2 = fit_model(name, fc_h, ts)
            fig_f.add_trace(go.Scatter(x=o2["mean"].index, y=o2["mean"].values, mode="lines", name=name,
                                       line=dict(color=MODEL_COLORS[name], dash="dot", width=1.5)))
    fig_f.update_yaxes(title_text=UNIT)
    style_fig(fig_f, height=500, title=f"Peramalan {TARGET_LABEL} {fc['Tahun'].iloc[0]}–{fc['Tahun'].iloc[-1]}")
    show_fig(fig_f)
    st.caption(f"Detail model: {out['info']}")

    section("Tabel hasil prediksi")
    view_fc = fc.copy()
    view_fc["Lebar_Interval_%"] = (view_fc["Upper_95"] - view_fc["Lower_95"]) / view_fc["Prediksi"] * 100
    st.dataframe(view_fc.drop(columns=["Tanggal"]).round(2), hide_index=True)
    st.download_button("Unduh hasil (CSV)", data=fc.to_csv(index=False).encode("utf-8"),
                       file_name=f"forecast_{fc_model.split()[0].lower()}_{fc_h}th.csv", mime="text/csv")
    st.caption("Kolom CSV sama dengan `forecast.csv` notebook (Tanggal, Tahun, Prediksi, Lower_95, Upper_95, Model).")

# =============================================================================
# TAB 4 — CRITICAL THINKING & KESIMPULAN
# =============================================================================
with tab4:
    resid_b = final["resid"].dropna()
    rt_b = residual_tests(resid_b, int(final.get("n_params", 0)))
    stt = stationarity_table(ts)
    yoy_last = (ts.pct_change() * 100).iloc[-2:]
    ro_best = ev["ro_metrics"].index[0]

    section("Kesimpulan",
            f"Semua angka dihitung dari model terbaik (**{best_name}**: {final['info']}), "
            "kecuali yang ditandai *analisis tambahan*.")
    note(
        f"Deret pajak dalam negeri bertren kuat, tidak musiman, dan stasioner setelah log + differencing. "
        f"Pada test set {test.index[0].year}–{test.index[-1].year}, **{best_name}** terbaik "
        f"(RMSE {mb['RMSE']:.1f}; MAPE {mb['MAPE']:.1f}%), namun rolling-origin memilih **{ro_best}**. "
        f"Ramalan: **{idn(f0['Prediksi'], 0)}** Triliun Rp pada {int(f0['Tahun'])} "
        f"[{idn(f0['Lower_95'], 0)}–{idn(f0['Upper_95'], 0)}] dan **{idn(fl['Prediksi'], 0)}** pada {int(fl['Tahun'])} "
        f"[{idn(fl['Lower_95'], 0)}–{idn(fl['Upper_95'], 0)}]. Gunakan sebagai indikasi arah dan rentang, bukan angka pasti.",
        "ok")

    sb1, sb2, sb3, sb4, sb5 = st.tabs(["1 · Model terpilih", "2 · Asumsi", "3 · Ketidakpastian",
                                       "4 · Keterbatasan", "Verifikasi"])

    # ---------------------------------------------------------------- 1
    with sb1:
        section("Interpretasi statistika model terpilih")
        if "order" in final:
            ap = arima_summary(ts, final["order"])
            st.dataframe(ap["table"].round(4), hide_index=True)
            g = np.expm1(ap["drift"]) * 100
            st.markdown(
                f"- **Drift = {ap['drift']:.4f}** pada skala log ≈ pertumbuhan **{g:.1f}% per tahun** dalam kondisi normal "
                f"(rata-rata historis log-growth: {np.log(ts).diff().mean():.4f}).")
            near = [m for m in ap["ma"] if abs(m) > 0.9]
            if near:
                note(
                    f"Koefisien MA = {', '.join(f'{m:.3f}' for m in near)} mendekati batas invertibilitas (±1) dengan standard error "
                    "sangat besar → **parameter tidak stabil secara statistik** dan faktor MA hampir meniadakan satu "
                    "differencing (indikasi tren-stasioner/over-differencing). Ini sejalan dengan hasil uji level + tren "
                    f"yang ambigu (ADF p = {stt.loc['Level — dengan trend deterministik', 'ADF_p']:.4f}).", "warn")
            alt = rw_drift_comparison(ts, FORECAST_H)
            st.markdown(
                f"- AICc model terpilih **{ap['aicc']:.2f}** vs ARIMA(0,1,0)+drift **{alt['aicc']:.2f}** "
                f"(selisih {abs(ap['aicc'] - alt['aicc']):.2f}); σ galat {ap['sigma']:.4f} vs {alt['sigma']:.4f} *(analisis tambahan)*. "
                "Selisih kecil dengan n = 17 → risiko overfit pada satu episode (mis. 2020–2022).")
            g_path = fc_best["Prediksi"].pct_change().mul(100)
            g_path.iloc[0] = (fc_best["Prediksi"].iloc[0] / ts.iloc[-1] - 1) * 100
            st.markdown(
                "- Pertumbuhan implisit ramalan: " + ", ".join(f"{int(y)}: {v:.1f}%" for y, v in zip(fc_best["Tahun"], g_path)) +
                f". Pertumbuhan aktual dua tahun terakhir: {yoy_last.iloc[0]:.1f}% dan {yoy_last.iloc[1]:.1f}%. "
                + ("Ramalan awal **melampaui drift** karena suku MA menganggap perlambatan terakhir sebagai guncangan yang akan "
                   "'dikoreksi' — asumsi yang perlu dikritisi." if g_path.iloc[0] > g * 1.15 else ""))
        else:
            st.markdown(f"Model terpilih: {final['info']}. Interpretasi koefisien rinci tersedia untuk model ARIMA.")

    # ---------------------------------------------------------------- 2
    with sb2:
        section("Evaluasi asumsi statistika")
        r_log = stt.loc["Log(Level)"]
        r_g = stt.loc["Diff ke-1 dari Log (≈ growth rate)"]
        assump = pd.DataFrame([
            ["Stasioneritas", "ADF/KPSS pada diff-1 log",
             f"ADF p = {r_g['ADF_p']:.4f}; KPSS p = {r_g['KPSS_p']:.4f}",
             "Terpenuhi" if (r_g["ADF_p"] < ALPHA and r_g["KPSS_p"] >= ALPHA) else "Perlu ditinjau"],
            ["Stasioneritas (log level)", "ADF/KPSS pada log(level)",
             f"ADF p = {r_log['ADF_p']:.4f}; KPSS p = {r_log['KPSS_p']:.4f}", r_log["Kesimpulan"]],
            ["Independensi residual (white noise)", f"Ljung-Box lag {rt_b['lb_lag']}, df {rt_b['model_df']}",
             f"Q = {rt_b['lb_stat']:.3f}; p = {rt_b['lb_p']:.4f}",
             "Tidak ada autokorelasi tersisa (daya uji rendah)" if rt_b["lb_p"] > ALPHA else "Ada autokorelasi tersisa"],
            ["Homoskedastisitas", "Rasio varians paruh akhir/awal; ARCH-LM (tambahan)",
             f"rasio = {rt_b['var_ratio']:.2f}; ARCH p = {rt_b['arch_p']:.3f}",
             "Tidak terbukti dilanggar, tetapi tidak dapat dipastikan (n kecil)" if rt_b["arch_p"] > ALPHA else "Indikasi heteroskedastisitas"],
            ["Normalitas galat", "Shapiro-Wilk",
             f"W = {rt_b['sw_stat']:.3f}; p = {rt_b['sw_p']:.4f}; skew = {rt_b['skew']:.2f}",
             "Terpenuhi" if rt_b["sw_p"] > ALPHA else "Dilanggar (ekor kiri berat)"],
        ], columns=["Asumsi", "Uji", "Hasil", "Kesimpulan"])
        st.dataframe(assump, hide_index=True)
        worst_year = int(resid_b.abs().idxmax().year)
        st.markdown(
            f"- Residual terbesar terjadi pada **{worst_year}** ({resid_b.loc[resid_b.abs().idxmax()]:.3f}, "
            f"≈ {resid_b.loc[resid_b.abs().idxmax()] / rt_b['std']:.1f}σ); pelanggaran normalitas dan selisih varians sebagian besar berasal dari titik ini.\n"
            "- **Konsekuensi:** titik prediksi tetap konsisten bila residual tidak berkorelasi, tetapi interval prediksi yang "
            "bergantung pada normalitas dan varians konstan menjadi kurang andal; risiko penurunan tajam cenderung diremehkan "
            "(batas bawah terlalu optimis). Autokorelasi yang tersisa akan membuat interval terlalu sempit.")

    # ---------------------------------------------------------------- 3
    with sb3:
        section("Penalaran terhadap ketidakpastian")
        rel = pd.DataFrame({
            "Tahun": fc_best["Tahun"],
            "Prediksi": fc_best["Prediksi"],
            "Batas bawah (%)": (fc_best["Lower_95"] / fc_best["Prediksi"] - 1) * 100,
            "Batas atas (%)": (fc_best["Upper_95"] / fc_best["Prediksi"] - 1) * 100,
            "Lebar (Rp T)": fc_best["Upper_95"] - fc_best["Lower_95"],
            "Lebar relatif (%)": (fc_best["Upper_95"] - fc_best["Lower_95"]) / fc_best["Prediksi"] * 100,
        })
        alt = rw_drift_comparison(ts, FORECAST_H)
        rel["Lebar relatif RW+drift (%) — tambahan"] = (alt["upper"] - alt["lower"]) / alt["mean"] * 100
        st.dataframe(rel.round(1), hide_index=True)
        w = rel["Lebar relatif (%)"].values
        flat = len(w) >= 3 and np.allclose(w[-3:], w[-1], rtol=0.01)
        st.markdown(
            "- Secara teori, pada deret ber-differencing galat ramalan terakumulasi sehingga lebar interval tumbuh ≈ √h: "
            "makin jauh horizon, makin banyak guncangan yang belum terjadi dan makin tidak pasti arah drift.")
        if flat:
            note("Pada model ini **lebar relatif berhenti naik** setelah 1–2 langkah (hanya lebar dalam rupiah yang membesar karena level naik). "
                 "Itu artefak koefisien MA ≈ −1 dan hampir pasti **terlalu percaya diri** untuk horizon jauh. Pembanding random walk + drift "
                 "(kolom terakhir) jauh lebih lebar.", "warn")
        st.markdown(
            "- Interval juga belum memasukkan ketidakpastian estimasi drift, ketidakpastian pemilihan model, dan ekor berat akibat 2020.\n"
            "- **Sikap pengambil keputusan:** pakai 1–2 tahun pertama sebagai ramalan informatif, tahun berikutnya sebagai skenario; "
            "gunakan batas bawah untuk komitmen belanja; bandingkan dengan model alternatif; perbarui ramalan setiap tahun.")

    # ---------------------------------------------------------------- 4
    with sb4:
        section("Keterbatasan model & rekomendasi")
        lim = [
            f"**Sampel kecil:** {len(ts)} observasi, test set {TEST_SIZE} titik; seluruh hasil indikatif.",
            "**Pola masa lalu belum tentu berlanjut:** lonjakan 2022 (+31,9%) dan perlambatan 2024–2025 tidak dapat diekstrapolasi dari tren rata-rata.",
            "**Nilai 2025 kemungkinan angka sementara/outlook** padahal menentukan suku MA dan ramalan awal; lakukan uji sensitivitas dengan/tanpa 2025.",
            "**Tanpa variabel eksogen:** pajak nominal dipengaruhi PDB nominal, inflasi, harga komoditas, dan perubahan tarif/kebijakan yang tidak ditangkap model univariat.",
            "**Risiko structural break:** 2020 (pandemi) dan 2022 (pemulihan/komoditas/kebijakan) adalah kandidat kuat; uji break berdaya rendah pada n = 18.",
        ]
        if ro_best != best_name:
            lim.append(f"**Pemilihan model sensitif:** ARIMA unggul di test set, tetapi rolling-origin memilih **{ro_best}** "
                       f"(MAE {ev['ro_metrics'].loc[ro_best, 'MAE']:.0f} vs {ev['ro_metrics'].loc[best_name, 'MAE']:.0f}).")
        if ev["fits_train"][best_name]["info"].split(",")[0] != final["info"].split(",")[0]:
            lim.append(f"**Model dievaluasi ≠ model diramalkan:** test set memakai {ev['fits_train'][best_name]['info'].split(',')[0]} "
                       f"(train), ramalan akhir memakai {final['info'].split(',')[0]} (seluruh data); akurasi test set tidak langsung berlaku untuk model final.")
        st.markdown("\n".join(f"- {x}" for x in lim))

        st.markdown("**Rekomendasi pengembangan analisis:**")
        st.markdown(
            "1. Tampilkan `summary()` ARIMA dan bandingkan ramalan/interval ARIMA(0,1,0)+drift vs model terpilih.\n"
            "2. Tambahkan dummy intervensi untuk 2020 dan 2022 (pencilan aditif / level shift) lalu periksa residual dan koefisien MA.\n"
            "3. Bangun model dengan regresor (PDB nominal, inflasi, harga komoditas, dummy kebijakan) atau modelkan rasio pajak terhadap PDB.\n"
            "4. Gunakan interval berbasis bootstrap residual/conformal atau ensemble ARIMA + Drift.\n"
            "5. Cari data bulanan/triwulanan realisasi APBN untuk menambah n.\n"
            "6. Sajikan hasil sebagai skenario (dasar, optimis, pesimis) dan evaluasi ulang tiap tahun.")

    # ---------------------------------------------------------------- Verifikasi konsistensi
    with sb5:
        section("Verifikasi konsistensi dengan output notebook",
                "Memastikan hasil dashboard sama dengan file keluaran notebook (dalam toleransi numerik).")

        def _rel(a, b):
            a, b = np.asarray(a, float), np.asarray(b, float)
            return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))

        checks = []
        f_ref = REF_DIR / "forecast.csv"
        m_ref = REF_DIR / "metrics.csv"
        s_ref = REF_DIR / "stationarity_summary.csv"
        h_ref = REF_DIR / "history.csv"
        if f_ref.exists():
            r = pd.read_csv(f_ref)
            checks.append(["forecast.csv (Prediksi, Lower_95, Upper_95)",
                           max(_rel(fc_best[c], r[c]) for c in ["Prediksi", "Lower_95", "Upper_95"]), 1e-3])
        if m_ref.exists():
            r = pd.read_csv(m_ref)
            mine = pd.concat([
                ev["metrics"].reset_index().assign(Evaluasi=f"test_{test.index[0].year}_{test.index[-1].year}"),
                ev["ro_metrics"].reset_index().assign(Evaluasi="rolling_origin_1step")], ignore_index=True)
            merged = r.merge(mine, on=["Model", "Evaluasi"], suffixes=("_ref", ""))
            checks.append(["metrics.csv (MAE, RMSE, MAPE, sMAPE)",
                           max(_rel(merged[c], merged[f"{c}_ref"]) for c in ["MAE", "RMSE", "MAPE", "sMAPE"]), 1e-4])
        if s_ref.exists():
            r = pd.read_csv(s_ref).set_index("series")
            checks.append(["stationarity_summary.csv (ADF/KPSS)",
                           float(np.max(np.abs(stt[["ADF_stat", "ADF_p", "KPSS_stat", "KPSS_p"]].values
                                               - r.loc[stt.index, ["ADF_stat", "ADF_p", "KPSS_stat", "KPSS_p"]].values))), 1e-3])
        if h_ref.exists():
            r = pd.read_csv(h_ref)
            checks.append(["history.csv (Aktual)", _rel(ts.values, r["Aktual"]), 1e-9])
        if checks:
            rep = pd.DataFrame(checks, columns=["Artefak notebook", "Selisih maks", "Toleransi"])
            rep["Status"] = np.where(rep["Selisih maks"] <= rep["Toleransi"], "Sama", "Berbeda")
            st.dataframe(rep, hide_index=True)
            if (rep["Status"] == "Sama").all():
                note("Seluruh hasil dashboard identik dengan output notebook (dalam toleransi numerik).", "ok")
                st.caption("Ramalan ARIMA diberi toleransi 0,1%: koefisien MA(2) ≈ −1 hampir tidak teridentifikasi, sehingga "
                           "optimizer dapat memberi selisih kecil (~0,01%) antar mesin/versi library.")
            else:
                note("Ada selisih di luar toleransi; biasanya karena versi statsmodels/scipy berbeda dari notebook (statsmodels 0.15.0).", "warn")
        else:
            note("Folder data/reference/ kosong — verifikasi dilewati.")
