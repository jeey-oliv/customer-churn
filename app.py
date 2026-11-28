"""
📡 Telco Customer Churn Prediction Dashboard 🐱 (tema platformer 8-bit)
================================================
Dashboard Streamlit bertema pastel (biru & pink) untuk memprediksi
apakah pelanggan telekomunikasi akan churn (berhenti berlangganan).

Berdasarkan notebook: telco-customer-churn-prediction-end-to-end-ml.ipynb
Model utama : Logistic Regression (C=10, class_weight="balanced")
Pembanding  : Random Forest & Gradient Boosting
Preprocess  : imputasi (median / most_frequent) + StandardScaler + OneHotEncoder

Pemuatan model:
1. Jika `telco_churn_model.pkl` ada & bisa dimuat -> dipakai sebagai Logistic Regression.
2. Jika tidak, semua model dilatih ulang otomatis dari
   `WA_Fn-UseC_-Telco-Customer-Churn.csv` dengan pipeline yang sama seperti notebook.
"""

from pathlib import Path
from urllib.parse import quote

import time

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, pairwise_distances,
                             precision_score, recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ════════════════════════════════════════════════════════════════
# 📞 KONFIGURASI & PALET WARNA
# ════════════════════════════════════════════════════════════════
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "telco_churn_model.pkl"
RANDOM_STATE = 42

# Palet: dominan biru pastel, sedikit pink
NAVY = "#2F4A68"
BLUE = "#A9D6F5"
BLUE_DARK = "#4A90C8"
SKY = "#CDEBFC"
SKY_TOP = "#B4E0FA"
PINK = "#F9C6D9"
PINK_DARK = "#EE94B8"
LAVENDER = "#C9DFF5"
MINT = "#BFE6DA"
PEACH = "#FFE6A7"
SUN = "#FFE08A"
TEXT = NAVY
PASTEL_SEQ = [BLUE_DARK, BLUE, PINK_DARK, "#7FB7E3", MINT, "#D3E6F7", PINK]
CHURN_COLORS = {"Bertahan": BLUE_DARK, "Churn": PINK_DARK}
PASTEL_SCALE = [[0, "#EEF7FE"], [0.5, BLUE], [1, BLUE_DARK]]

NUM_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]

COLUMN_DICT = {
    "customerID": "ID unik pelanggan (dihapus sebelum training)",
    "gender": "Jenis kelamin (Male / Female)",
    "SeniorCitizen": "Pelanggan lansia ≥ 65 tahun (1 = ya, 0 = tidak)",
    "Partner": "Memiliki pasangan (Yes / No)",
    "Dependents": "Memiliki tanggungan (Yes / No)",
    "tenure": "Lama berlangganan dalam bulan",
    "PhoneService": "Berlangganan layanan telepon",
    "MultipleLines": "Memiliki lebih dari satu saluran telepon",
    "InternetService": "Jenis internet (DSL / Fiber optic / No)",
    "OnlineSecurity": "Add-on keamanan online",
    "OnlineBackup": "Add-on backup online",
    "DeviceProtection": "Add-on proteksi perangkat",
    "TechSupport": "Add-on dukungan teknis",
    "StreamingTV": "Add-on streaming TV",
    "StreamingMovies": "Add-on streaming film",
    "Contract": "Jenis kontrak (Month-to-month / One year / Two year)",
    "PaperlessBilling": "Tagihan elektronik tanpa kertas",
    "PaymentMethod": "Metode pembayaran",
    "MonthlyCharges": "Biaya bulanan ($)",
    "TotalCharges": "Total biaya selama berlangganan ($)",
    "Churn": "Target: pelanggan berhenti berlangganan (Yes / No)",
}

NOTEBOOK_CV = pd.DataFrame({
    "Model": ["Gradient Boosting", "Logistic Regression", "Random Forest"],
    "Accuracy": [0.8033, 0.7488, 0.7888],
    "F1": [0.5902, 0.6286, 0.5439],
    "ROC-AUC": [0.8478, 0.8459, 0.8247],
    "ROC-AUC Std": [0.0122, 0.0124, 0.0126],
})

st.set_page_config(
    page_title="Churn Kitty Telco 📡",
    page_icon="🐱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════
# 🎨 CSS: TEMA PASTEL + STIKER
# ════════════════════════════════════════════════════════════════
def pixel_svg(grid: list, colors: dict, px: int = 4, cls: str = "") -> str:
    """Ubah grid karakter menjadi SVG pixel-art (setiap karakter = 1 pixel)."""
    h, w = len(grid), max(len(r) for r in grid)
    rects = []
    for y, row in enumerate(grid):
        for x, ch in enumerate(row):
            if ch in colors:
                rects.append(f'<rect x="{x}" y="{y}" width="1.02" height="1.02" fill="{colors[ch]}"/>')
    return (f'<svg class="{cls}" width="{w * px}" height="{h * px}" viewBox="0 0 {w} {h}" '
            f'shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg">{"".join(rects)}</svg>')


PIX_COLORS = {"k": NAVY, "w": "#FFFFFF", "p": PINK, "b": BLUE_DARK, "l": BLUE,
              "m": "#5A6F8C", "y": SUN, "r": PINK_DARK, "g": "#9ED9C8", "s": SKY}

# Kucing kecil ber-headset (jagoan)
CAT_GRID = [
    "..k......k....",
    ".kpk....kpk...",
    ".kwwkkkkwwk...",
    "bkwwwwwwwwkb..",
    "bkwkwwwwkwkb..",
    "bkwwwwwwwwkb..",
    ".kpwwkkwwpkm..",
    "..kwwwwwwkm...",
    "...kkkkkkmm...",
    "...kwwwwk.....",
    "...kwkkwk.....",
]
# Menara sinyal
TOWER_GRID = [
    "....r....",
    "...kkk...",
    "....k....",
    "...kbk...",
    "...kkk...",
    "..kb.bk..",
    "..kkbkk..",
    "..kb.bk..",
    ".kb.k.bk.",
    ".kkkkkkk.",
    ".kb...bk.",
    "kb.k.k.bk",
    "kb..k..bk",
    "kkkkkkkkk",
]
WAVE_L = ["..k", ".k.", "k..", "k..", ".k.", "..k"]
WAVE_R = ["k..", ".k.", "..k", "..k", ".k.", "k.."]
# Telepon retro
PHONE_GRID = [
    ".kkkkkkkkkkkk.",
    "kbbbbbbbbbbbbk",
    "kbbkk....kkbbk",
    ".kk..kkkk..kk.",
    "....kbbbbk....",
    "...kblwlwbk...",
    "..kbbwlwlbbk..",
    "..kbblwlwbbk..",
    "..kkkkkkkkkk..",
]
# Amplop pesan
MAIL_GRID = [
    "kkkkkkkkkk",
    "kwkwwwwkwk",
    "kwwkwwkwwk",
    "kwwwkkwwwk",
    "kwwwwwwwwk",
    "kkkkkkkkkk",
]
CLOUD_GRID = [
    ".....kkkk.......",
    "....kwwwwk.kkk..",
    "..kkwwwwwwkwwwk.",
    ".kwwwwwwwwwwwwwk",
    "kwwwwwwwwwwwwwwk",
    ".kkkkkkkkkkkkkk.",
]

CAT_SVG = pixel_svg(CAT_GRID, PIX_COLORS, 4, "cat")
CAT_BIG = pixel_svg(CAT_GRID, PIX_COLORS, 6, "cat")
TOWER_SVG = pixel_svg(TOWER_GRID, PIX_COLORS, 5, "tower")
WAVES_SVG = (pixel_svg(WAVE_L, {"k": BLUE_DARK}, 5, "wave w1")
             + pixel_svg(WAVE_R, {"k": BLUE_DARK}, 5, "wave w2"))
PHONE_SVG = pixel_svg(PHONE_GRID, PIX_COLORS, 4, "phone")
MAIL_SVG = pixel_svg(MAIL_GRID, PIX_COLORS, 3, "mail")


def _bg_svg() -> str:
    """Latar: awan pixel + bukit pixel bertingkat (dipakai sebagai background CSS)."""
    cloud = {"k": "#CFE6F7", "w": "#FFFFFF"}

    def cloud_at(gx, gy, scale):
        out = []
        for y, row in enumerate(CLOUD_GRID):
            for x, ch in enumerate(row):
                if ch in cloud:
                    out.append(f'<rect x="{gx + x * scale}" y="{gy + y * scale}" width="{scale}" '
                               f'height="{scale}" fill="{cloud[ch]}"/>')
        return "".join(out)

    clouds = cloud_at(40, 60, 6) + cloud_at(520, 20, 5) + cloud_at(900, 110, 4)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="260" '
            f'shape-rendering="crispEdges">{clouds}</svg>')


def _hills_svg() -> str:
    steps_back = [(0, 70), (40, 60), (80, 50), (120, 44), (180, 50), (220, 60), (260, 70),
                  (300, 80), (360, 66), (400, 56), (460, 62), (500, 74), (560, 84)]
    steps_front = [(0, 96), (60, 88), (100, 80), (160, 76), (220, 84), (260, 92),
                   (320, 98), (380, 90), (430, 84), (490, 90), (540, 98)]

    def layer(steps, fill, edge):
        out = []
        for i, (x, top) in enumerate(steps):
            nx = steps[i + 1][0] if i + 1 < len(steps) else 600
            out.append(f'<rect x="{x}" y="{top}" width="{nx - x}" height="{130 - top}" fill="{fill}"/>')
            out.append(f'<rect x="{x}" y="{top}" width="{nx - x}" height="4" fill="{edge}"/>')
        return "".join(out)

    return ('<svg xmlns="http://www.w3.org/2000/svg" width="600" height="130" shape-rendering="crispEdges">'
            + layer(steps_back, "#CDE8F6", "#B3DAF0") + layer(steps_front, "#BFE6DA", "#A3D6C6")
            + '<rect x="0" y="118" width="600" height="12" fill="#A3D6C6"/></svg>')


def _data_uri(svg: str) -> str:
    return "data:image/svg+xml;utf8," + quote(svg)


CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@500;700&family=Quicksand:wght@400;500;600;700&display=swap');

.stApp {{
    background-color: {SKY_TOP};
    background-image:
        url("{_data_uri(_hills_svg())}"),
        url("{_data_uri(_bg_svg())}"),
        linear-gradient(180deg, {SKY_TOP} 0%, {SKY} 55%, #EEF8FF 100%);
    background-repeat: repeat-x, repeat-x, no-repeat;
    background-position: left bottom, left 40px, center;
    background-attachment: fixed, fixed, fixed;
}}
[data-testid="stHeader"] {{ background: transparent; }}
.stApp :is(p, li, label, td, th, input, textarea, button,
           [data-testid="stMetricValue"], [data-testid="stMetricLabel"]) {{
    font-family: 'Quicksand', sans-serif !important;
    color: {TEXT};
}}
.stApp :is(h1, h2, h3, h4) {{
    font-family: 'Pixelify Sans', 'Quicksand', sans-serif !important;
    color: {NAVY} !important; font-weight: 700 !important; letter-spacing: .5px;
}}

/* Sidebar: panel pixel */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #DDF0FD 0%, #EAF6FF 70%, #FCEFF5 100%);
    border-right: 4px solid {BLUE_DARK};
    box-shadow: 4px 0 0 #CFE6F7;
}}

/* Header: panel level */
.hero {{
    background: rgba(255,255,255,.88);
    border: 4px solid {NAVY};
    box-shadow: 0 0 0 4px #FFFFFF, 8px 8px 0 4px {BLUE};
    border-radius: 4px;
    padding: 18px 24px 0 24px; margin: 6px 6px 22px 6px;
}}
.hero h1 {{ margin: 0 !important; font-size: 2.1rem !important; }}
.hero p  {{ margin: 6px 0 8px 0; font-size: 1.02rem; }}
.stage {{
    position: relative; height: 104px; margin-top: 10px;
    border-top: 4px dashed #CFE6F7;
    background: repeating-linear-gradient(90deg, #BFE6DA 0 16px, #A3D6C6 16px 32px) bottom / 100% 10px no-repeat;
    overflow: hidden;
}}
.stage .runner {{ position: absolute; bottom: 10px; left: 0; animation: walk 9s steps(36) infinite; }}
.stage .runner .cat {{ animation: hop .5s steps(2) infinite; }}
.stage .bubble {{
    position: absolute; bottom: 48px; left: -6px; background: #fff; border: 3px solid {NAVY};
    font-family: 'Pixelify Sans', sans-serif; font-size: 12px; padding: 1px 6px; white-space: nowrap;
    color: {NAVY};
}}
.stage .goal {{ position: absolute; right: 26px; bottom: 10px; display: flex; align-items: flex-end; gap: 2px; }}
.stage .goal .tower {{ margin: 0 2px; }}
.stage .goal .wave {{ margin-bottom: 38px; animation: blink 1.2s steps(2) infinite; }}
.stage .goal .w2 {{ animation-delay: .6s; }}
.stage .mailfly {{ position: absolute; bottom: 52px; left: 10%; animation: fly 9s linear infinite; opacity: .9; }}
.stage .bars {{ position: absolute; right: 150px; bottom: 14px; }}
@keyframes walk {{ 0% {{ transform: translateX(0); }} 100% {{ transform: translateX(calc(100vw - 620px)); }} }}
@keyframes hop  {{ 0% {{ transform: translateY(0); }} 100% {{ transform: translateY(-3px); }} }}
@keyframes blink {{ 0% {{ opacity: 1; }} 100% {{ opacity: .15; }} }}
@keyframes fly {{ 0% {{ transform: translate(0, 0); opacity: 0; }} 10% {{ opacity: 1; }}
                  90% {{ opacity: 1; }} 100% {{ transform: translate(calc(100vw - 680px), -12px); opacity: 0; }} }}
@keyframes ring {{ 0%, 80%, 100% {{ transform: rotate(0); }} 84% {{ transform: rotate(-12deg); }}
                   88% {{ transform: rotate(12deg); }} 92% {{ transform: rotate(-12deg); }} 96% {{ transform: rotate(12deg); }} }}

/* Bar sinyal pixel */
.sig {{ display: inline-flex; align-items: flex-end; gap: 3px; height: 26px; }}
.sig i {{ width: 7px; background: {BLUE_DARK}; border: 2px solid {NAVY}; display: inline-block; }}
.sig i.off {{ background: #E3EEF7; border-color: #B7CDE0; }}

/* Kartu pixel */
.cute-card {{
    background: rgba(255,255,255,.92);
    border: 3px solid {NAVY};
    box-shadow: 5px 5px 0 {BLUE};
    border-radius: 4px;
    padding: 16px 18px; margin: 4px 8px 16px 0;
}}
.cute-card h4 {{ margin: 0 0 6px 0; font-size: 1.05rem !important; }}
.cute-card.blue {{ box-shadow: 5px 5px 0 {PINK}; }}
.badge {{
    display: inline-block; padding: 3px 12px; border: 2px solid {NAVY}; border-radius: 2px;
    font-family: 'Pixelify Sans', sans-serif; font-size: .9rem; margin: 2px 4px 8px 0;
}}
.badge.pink {{ background: #FCE3EE; color: {NAVY}; }}
.badge.blue {{ background: #DCEFFC; color: {NAVY}; }}
.badge.lav  {{ background: #E8F4FF; color: {NAVY}; }}

/* Metrik */
[data-testid="stMetric"] {{
    background: rgba(255,255,255,.92); border: 3px solid {NAVY}; border-radius: 4px;
    box-shadow: 5px 5px 0 {BLUE}; padding: 12px 16px;
}}
[data-testid="stMetricValue"] {{ color: {BLUE_DARK} !important; font-size: 1.75rem !important;
    font-family: 'Pixelify Sans', 'Quicksand', sans-serif !important; }}
[data-testid="stMetricValue"] > div {{ overflow: visible !important; white-space: normal !important; }}

/* Tabs */
.stTabs [role="tablist"] {{ gap: 6px; flex-wrap: wrap; }}
.stTabs [role="tab"] {{
    background: rgba(255,255,255,.85); border: 3px solid {NAVY}; border-bottom: none;
    border-radius: 4px 4px 0 0; padding: 6px 14px;
}}
.stTabs [role="tab"] p {{ font-family: 'Pixelify Sans', 'Quicksand', sans-serif !important; font-size: 1rem; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: #DCEFFC !important; box-shadow: inset 0 -4px 0 {PINK_DARK}; }}

/* Tombol pixel */
.stButton > button, .stDownloadButton > button {{
    border-radius: 3px !important; background: {BLUE_DARK} !important; color: #fff !important;
    border: 3px solid {NAVY} !important; box-shadow: 4px 4px 0 {NAVY} !important;
    font-weight: 700 !important; transition: transform .08s;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{ background: #3B80B8 !important; }}
.stButton > button:active, .stDownloadButton > button:active {{
    transform: translate(3px, 3px); box-shadow: 1px 1px 0 {NAVY} !important; }}
.stButton > button p, .stDownloadButton > button p {{
    color: #fff !important; font-family: 'Pixelify Sans', 'Quicksand', sans-serif !important; font-size: 1.02rem; }}

/* Form, expander, tabel, grafik */
[data-testid="stExpander"] details {{
    background: rgba(255,255,255,.85); border: 3px solid {NAVY} !important; border-radius: 4px !important; }}
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {{
    background: rgba(255,255,255,.92); border: 3px solid {NAVY}; border-radius: 4px;
    box-shadow: 5px 5px 0 #CFE6F7; padding: 6px;
}}
[data-testid="stFileUploaderDropzone"] {{ background: #F2F9FF; border: 3px dashed {BLUE_DARK}; border-radius: 4px; }}

/* Telepon berdering di pojok */
.ringer {{ position: fixed; right: 22px; bottom: 26px; z-index: 5; pointer-events: none;
          animation: ring 3s infinite; filter: drop-shadow(3px 3px 0 rgba(47,74,104,.25)); }}
.footer {{ text-align: center; padding: 18px 0 70px 0; font-family: 'Pixelify Sans', sans-serif; color: {NAVY}; }}
</style>
<div class="ringer">{PHONE_SVG}</div>
"""
st.markdown("\n".join(line.strip() for line in CUSTOM_CSS.splitlines()), unsafe_allow_html=True)


def signal_html(strength: float) -> str:
    lit = int(np.ceil(max(0.0, min(1.0, strength)) * 5))
    return '<span class="sig">' + "".join(
        f'<i class="{"" if i < lit else "off"}" style="height:{6 + i * 5}px"></i>' for i in range(5)) + "</span>"


def cute_card(title: str, body: str, variant: str = "") -> None:
    st.markdown(f'<div class="cute-card {variant}"><h4>{title}</h4>{body}</div>',
                unsafe_allow_html=True)


def section(title: str, caption: str = "") -> None:
    st.markdown(f"### {title}")
    if caption:
        st.caption(caption)


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.65)",
        font=dict(family="Quicksand, sans-serif", color=TEXT, size=13),
        title_font=dict(size=16),
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(bgcolor="rgba(255,255,255,0.6)"),
        colorway=PASTEL_SEQ,
    )
    fig.update_xaxes(gridcolor="#E3EEF7", zerolinecolor="#D3E3F0")
    fig.update_yaxes(gridcolor="#E3EEF7", zerolinecolor="#D3E3F0")
    return fig


def show(fig: go.Figure, height: int = 380) -> None:
    st.plotly_chart(style_fig(fig, height), width="stretch")


# ════════════════════════════════════════════════════════════════
# 🧹 DATA & MODEL
# ════════════════════════════════════════════════════════════════
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Pembersihan sama seperti notebook."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=["customerID"], errors="ignore")
    if "Churn" in df.columns and not pd.api.types.is_numeric_dtype(df["Churn"]):
        df["Churn"] = df["Churn"].astype(str).str.strip().map({"Yes": 1, "No": 0})
    return df


def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))])
    return ColumnTransformer([("num", num_pipe, NUM_COLS), ("cat", cat_pipe, CAT_COLS)])


def build_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            C=10, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


@st.cache_data(show_spinner=False)
def load_raw():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


@st.cache_data(show_spinner=False)
def load_data():
    raw = load_raw()
    return None if raw is None else clean_data(raw)


@st.cache_resource(show_spinner="🐱 Kucing sedang melatih model... menyambungkan sinyal 📶")
def train_all_models():
    df = load_data()
    result = {"models": {}, "source": {}, "split": None}
    if df is None:
        if MODEL_PATH.exists():
            try:
                result["models"]["Logistic Regression"] = joblib.load(MODEL_PATH)
                result["source"]["Logistic Regression"] = "file .pkl notebook"
            except Exception:
                pass
        return result

    X, y = df[FEATURES], df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    result["split"] = (X_train, X_test, y_train, y_test)

    for name, clf in build_models().items():
        if name == "Logistic Regression" and MODEL_PATH.exists():
            try:
                result["models"][name] = joblib.load(MODEL_PATH)
                result["source"][name] = "file .pkl notebook"
                continue
            except Exception:
                pass
        pipe = Pipeline([("prep", build_preprocessor()), ("model", clf)])
        pipe.fit(X_train, y_train)
        result["models"][name] = pipe
        result["source"][name] = "dilatih dari CSV"
    return result


@st.cache_data(show_spinner=False)
def evaluate_all(_bundle_id: int):
    bundle = train_all_models()
    if bundle["split"] is None:
        return None
    _, X_test, _, y_test = bundle["split"]
    rows, curves, probas = [], {}, {}
    for name, model in bundle["models"].items():
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y_test, proba)
        curves[name] = (fpr, tpr)
        probas[name] = proba
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba),
        })
    return pd.DataFrame(rows), curves, probas, y_test.to_numpy()


def pretty_feature(name: str) -> str:
    name = name.split("__", 1)[-1]
    for c in CAT_COLS:
        if name.startswith(c + "_"):
            return f"{c}: {name[len(c) + 1:]}"
    return name


def feature_importance(model) -> pd.Series | None:
    try:
        names = [pretty_feature(n) for n in model.named_steps["prep"].get_feature_names_out()]
        clf = model.named_steps["model"]
        if hasattr(clf, "coef_"):
            return pd.Series(clf.coef_[0], index=names)
        if hasattr(clf, "feature_importances_"):
            return pd.Series(clf.feature_importances_, index=names)
    except Exception:
        return None
    return None


def risk_level(p: float) -> tuple[str, str]:
    if p < 0.35:
        return "Rendah 📶", "blue"
    if p < 0.65:
        return "Sedang 📳", "lav"
    return "Tinggi 📵", "pink"


def gauge(p: float, threshold: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number={"suffix": "%", "font": {"size": 44, "color": BLUE_DARK}},
        title={"text": "Peluang Churn 🐾"},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": TEXT},
            "bar": {"color": NAVY, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 2, "bordercolor": "#D3E3F0",
            "steps": [
                {"range": [0, 35], "color": "#DDEFFB"},
                {"range": [35, 65], "color": "#BFE0F7"},
                {"range": [65, 100], "color": "#FDE1EC"},
            ],
            "threshold": {"line": {"color": PINK_DARK, "width": 4},
                          "thickness": 0.85, "value": threshold * 100},
        },
    ))
    return fig


def retention_tips(c: dict) -> list[str]:
    tips = []
    if c["Contract"] == "Month-to-month":
        tips.append("📝 Tawarkan diskon untuk pindah ke kontrak **1 atau 2 tahun**.")
    if c["tenure"] < 12:
        tips.append("🎁 Pelanggan masih baru: beri **program loyalitas / welcome bonus**.")
    if c["InternetService"] == "Fiber optic":
        tips.append("📶 Cek kepuasan layanan **Fiber optic** (harga & kualitas jaringan).")
    if c["PaymentMethod"] == "Electronic check":
        tips.append("💳 Dorong ke **pembayaran otomatis** (bank transfer / kartu kredit).")
    if c["TechSupport"] == "No":
        tips.append("🛠️ Tawarkan **trial gratis Tech Support**.")
    if c["OnlineSecurity"] == "No":
        tips.append("🔒 Tawarkan add-on **Online Security**.")
    if c["MonthlyCharges"] > 80:
        tips.append("💰 Tinjau paket agar **tagihan bulanan** lebih sesuai.")
    if c["PaperlessBilling"] == "Yes" and c["Contract"] == "Month-to-month":
        tips.append("📧 Kirim **email personal** berisi penawaran khusus.")
    return tips


# ════════════════════════════════════════════════════════════════
# 🧩 CLUSTERING: K-MEANS, K-MEDOIDS, K-MODES, K-PROTOTYPES
# ════════════════════════════════════════════════════════════════
CLUSTER_NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CLUSTER_CAT_DEFAULT = ["Contract", "InternetService", "PaymentMethod",
                       "TechSupport", "OnlineSecurity", "PaperlessBilling"]
CLUSTER_CAT_OPTIONS = CAT_COLS + ["SeniorCitizen"]
CLUSTER_ALGOS = {
    "K-Means": "Numerik + one-hot · pusat cluster = rata-rata (centroid)",
    "K-Medoids": "Numerik + one-hot · pusat cluster = pelanggan asli (medoid), tahan outlier",
    "K-Modes": "Kategorikal saja · pusat cluster = modus (nilai terbanyak)",
    "K-Prototypes": "Campuran numerik + kategorikal · pusat cluster = centroid + modus",
}
SEGMENT_COLORS = [BLUE_DARK, PINK_DARK, "#7FC8A9", SUN, "#8C9EEB", "#7FB7E3", "#F4A988", "#B8A1E3"]


def cluster_sample(data: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Ambil sampel; TotalCharges kosong (tenure 0) diisi 0; SeniorCitizen jadi Yes/No."""
    out = data.sample(min(n, len(data)), random_state=seed).reset_index(drop=True).copy()
    out["TotalCharges"] = out["TotalCharges"].fillna(0.0)
    out["SeniorCitizen"] = out["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna(out["SeniorCitizen"])
    return out


def mixed_matrix(data: pd.DataFrame, cats: list) -> np.ndarray:
    """Numerik terstandardisasi + one-hot kategorikal."""
    num = StandardScaler().fit_transform(data[CLUSTER_NUM])
    if not cats:
        return num
    return np.hstack([num, pd.get_dummies(data[cats].astype(str)).to_numpy(dtype=float)])


def binned_categorical(data: pd.DataFrame, cats: list) -> pd.DataFrame:
    """Untuk K-Modes: atribut numerik diubah menjadi kategori."""
    out = data[cats].astype(str).copy() if cats else pd.DataFrame(index=data.index)
    out["tenure_bin"] = pd.cut(data["tenure"], [-1, 12, 24, 48, 100],
                               labels=["0-12", "13-24", "25-48", "49+"]).astype(str)
    out["monthly_bin"] = pd.qcut(data["MonthlyCharges"], 4,
                                 labels=["Murah", "Sedang", "Mahal", "Premium"]).astype(str)
    return out


def kmedoids(X: np.ndarray, k: int, seed: int, max_iter: int = 100):
    """K-Medoids (alternating) dengan inisialisasi k-medoids++, tanpa library tambahan."""
    rng = np.random.default_rng(seed)
    D = pairwise_distances(X)
    n = len(X)
    medoids = [int(rng.integers(n))]
    for _ in range(1, k):
        d = D[:, medoids].min(axis=1) ** 2
        p = d / d.sum() if d.sum() > 0 else np.full(n, 1 / n)
        medoids.append(int(rng.choice(n, p=p)))
    medoids = np.array(medoids)
    for _ in range(max_iter):
        labels = D[:, medoids].argmin(axis=1)
        new = medoids.copy()
        for j in range(k):
            idx = np.where(labels == j)[0]
            if len(idx):
                new[j] = idx[D[np.ix_(idx, idx)].sum(axis=1).argmin()]
        if set(new) == set(medoids):
            medoids = new
            break
        medoids = new
    labels = D[:, medoids].argmin(axis=1)
    return labels, medoids, float(D[np.arange(n), medoids[labels]].sum())


@st.cache_data(show_spinner=False)
def run_cluster(algo: str, k: int, data: pd.DataFrame, cats: tuple, seed: int):
    """Return: labels, cost, info pusat cluster, durasi (detik)."""
    cats = list(cats)
    start = time.time()
    center = None
    if algo == "K-Means":
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(mixed_matrix(data, cats))
        labels, cost = km.labels_, float(km.inertia_)
    elif algo == "K-Medoids":
        labels, medoids, cost = kmedoids(mixed_matrix(data, cats), k, seed)
        center = medoids.tolist()
    elif algo == "K-Modes":
        Xc = binned_categorical(data, cats)
        km = KModes(n_clusters=k, init="Huang", n_init=5, random_state=seed).fit(Xc.to_numpy())
        labels, cost = km.labels_, float(km.cost_)
        center = pd.DataFrame(km.cluster_centroids_, columns=Xc.columns).to_dict("records")
    else:
        num = StandardScaler().fit_transform(data[CLUSTER_NUM])
        cat_part = (data[cats].astype(str).to_numpy() if cats
                    else binned_categorical(data, [])[["tenure_bin"]].to_numpy())
        X = np.hstack([num, cat_part]).astype(object)
        kp = KPrototypes(n_clusters=k, init="Cao", n_init=3, random_state=seed).fit(
            X, categorical=list(range(num.shape[1], X.shape[1])))
        labels, cost = kp.labels_, float(kp.cost_)
    return np.asarray(labels, dtype=int), cost, center, time.time() - start


def safe_silhouette(data: pd.DataFrame, cats: list, labels: np.ndarray) -> float:
    if len(set(labels)) < 2:
        return float("nan")
    X = mixed_matrix(data, cats)
    return float(silhouette_score(X, labels, sample_size=min(1500, len(X)), random_state=RANDOM_STATE))


def segment_personas(prof: pd.DataFrame) -> dict:
    """Nama persona bertema telekomunikasi berdasarkan churn & tagihan."""
    order = prof["ChurnRate"].sort_values(ascending=False).index.tolist()
    med_bill = prof["Tagihan"].median()
    names = {}
    for pos, seg in enumerate(order):
        if pos == 0:
            names[seg] = "📵 Rawan Putus"
        elif pos == len(order) - 1:
            names[seg] = "📞 Pelanggan Setia"
        elif prof.loc[seg, "Tagihan"] >= med_bill:
            names[seg] = "💎 Pengguna Premium"
        else:
            names[seg] = "📶 Pengguna Hemat"
    return names


# ════════════════════════════════════════════════════════════════
# 🚀 MUAT SEMUA
# ════════════════════════════════════════════════════════════════
raw_df = load_raw()
df = load_data()
bundle = train_all_models()
models = bundle["models"]

# ── Header: panel "level" dengan kucing kecil berjalan menuju menara sinyal ──
st.markdown(" ".join(line.strip() for line in f"""
<div class="hero">
  <h1>📡 Telco Customer Churn Dashboard</h1>
  <p>Prediksi pelanggan yang berisiko <b>berhenti berlangganan</b> dengan Machine Learning,
  dari eksplorasi data, segmentasi, sampai rekomendasi bisnis 📶</p>
  <span class="badge blue">📞 Logistic Regression</span>
  <span class="badge lav">📶 Random Forest</span>
  <span class="badge pink">✉️ Gradient Boosting</span>
  <span class="badge blue">🧩 Clustering</span>
  <div class="stage">
    <div class="mailfly">{MAIL_SVG}</div>
    <div class="runner"><div class="bubble">halo? 📞</div>{CAT_SVG}</div>
    <div class="bars">{signal_html(1.0)}</div>
    <div class="goal">{pixel_svg(WAVE_L, {"k": BLUE_DARK}, 5, "wave w1")}{TOWER_SVG}{pixel_svg(WAVE_R, {"k": BLUE_DARK}, 5, "wave w2")}</div>
  </div>
</div>
""".splitlines()), unsafe_allow_html=True)

if not models:
    st.error(
        "🙀 Model belum bisa disiapkan.\n\n"
        "Taruh file **`WA_Fn-UseC_-Telco-Customer-Churn.csv`** (dataset Kaggle) di folder yang sama "
        "dengan `app.py`, lalu muat ulang halaman. File `telco_churn_model.pkl` bersifat opsional."
    )
    st.stop()

# ── Sidebar ──
with st.sidebar:
    st.markdown(f'<div style="text-align:center;margin-top:4px">'
                f'{pixel_svg(WAVE_L, {"k": BLUE_DARK}, 6, "")}{pixel_svg(TOWER_GRID, PIX_COLORS, 7, "")}'
                f'{pixel_svg(WAVE_R, {"k": BLUE_DARK}, 6, "")}&nbsp;{CAT_SVG}</div>',
                unsafe_allow_html=True)
    st.markdown("<h2 style='text-align:center;margin-top:4px'>Churn Kitty Telco</h2>",
                unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### ⚙️ Pengaturan")
    model_name = st.selectbox("🤖 Pilih model untuk prediksi", list(models.keys()))
    threshold = st.slider(
        "🎚️ Ambang batas churn", 0.10, 0.90, 0.50, 0.05,
        help="Pelanggan diprediksi churn jika probabilitasnya ≥ ambang batas. "
             "Turunkan untuk menangkap lebih banyak pelanggan berisiko.",
    )
    st.caption(f"Sumber model: {bundle['source'].get(model_name, '-')}")
    st.markdown("---")
    st.markdown("#### 📦 Info Dataset")
    if df is not None:
        st.markdown(
            f"- 👥 **{len(df):,}** pelanggan\n"
            f"- 🧩 **{len(FEATURES)}** fitur input\n"
            f"- 💔 Churn rate **{df['Churn'].mean():.1%}**"
        )
    else:
        st.caption("Dataset CSV tidak ditemukan, hanya fitur prediksi yang aktif.")
    st.markdown("---")
    st.caption("📦 Dataset: [Telco Customer Churn (Kaggle)]"
               "(https://www.kaggle.com/datasets/blastchar/telco-customer-churn)")

model = models[model_name]

tabs = st.tabs([
    "🏠 Beranda", "📊 Eksplorasi Data", "🔮 Prediksi Pelanggan",
    "📂 Prediksi Massal", "🧪 Performa Model", "💡 Insight & Rekomendasi",
    "🧩 Segmentasi Pelanggan", "📖 Tentang",
])

# ════════════════════════════════════════════════════════════════
# 🏠 TAB 1: BERANDA
# ════════════════════════════════════════════════════════════════
with tabs[0]:
    if df is None:
        st.info("🐱 Upload dataset CSV ke repository untuk melihat ringkasan data.")
    else:
        section("✨ Ringkasan Cepat")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("👥 Total Pelanggan", f"{len(df):,}")
        c2.metric("💔 Churn", f"{int(df['Churn'].sum()):,}", f"{df['Churn'].mean():.1%}",
                  delta_color="inverse")
        c3.metric("📅 Avg Tenure", f"{df['tenure'].mean():.1f} bln")
        c4.metric("💵 Biaya/Bulan", f"${df['MonthlyCharges'].mean():.2f}")
        lost = df.loc[df["Churn"] == 1, "MonthlyCharges"].sum()
        c5.metric("💸 Hilang/Bulan", f"${lost:,.0f}")

        left, right = st.columns([1, 1.4])
        with left:
            counts = df["Churn"].map({0: "Bertahan", 1: "Churn"}).value_counts().reset_index()
            counts.columns = ["Status", "Jumlah"]
            fig = px.pie(counts, names="Status", values="Jumlah", hole=0.55,
                         color="Status", color_discrete_map=CHURN_COLORS,
                         title="🥧 Komposisi Pelanggan")
            fig.update_traces(textinfo="percent+label",
                              marker=dict(line=dict(color="white", width=3)))
            show(fig)
        with right:
            rate = df.groupby("Contract")["Churn"].mean().reset_index()
            fig = px.bar(rate, x="Contract", y="Churn", text_auto=".1%",
                         color="Contract", color_discrete_sequence=[PINK, LAVENDER, BLUE],
                         title="📝 Churn Rate per Jenis Kontrak")
            fig.update_layout(showlegend=False, yaxis_tickformat=".0%", yaxis_title="Churn rate")
            fig.update_traces(marker_line_width=0)
            show(fig)

        a, b = st.columns(2)
        with a:
            m2m = df[df["Contract"] == "Month-to-month"]["Churn"].mean()
            two = df[df["Contract"] == "Two year"]["Churn"].mean()
            cute_card("🐱 Tahukah kamu?",
                      f"<p>Pelanggan kontrak <b>bulanan</b> churn sebesar <b>{m2m:.1%}</b>, "
                      f"sedangkan kontrak <b>2 tahun</b> hanya <b>{two:.1%}</b>.</p>")
        with b:
            new = df[df["tenure"] <= 12]["Churn"].mean()
            old = df[df["tenure"] > 48]["Churn"].mean()
            cute_card("📞 Pelanggan baru lebih rentan",
                      f"<p>Tenure ≤ 12 bulan churn <b>{new:.1%}</b>, "
                      f"sedangkan tenure > 48 bulan hanya <b>{old:.1%}</b>.</p>", "blue")

        section("🗂️ Cuplikan Dataset", "Gunakan filter untuk melihat sebagian data, lalu unduh jika perlu.")
        f1, f2, f3 = st.columns(3)
        pick_contract = f1.multiselect("Kontrak", sorted(raw_df["Contract"].unique()),
                                       default=sorted(raw_df["Contract"].unique()))
        pick_internet = f2.multiselect("Internet", sorted(raw_df["InternetService"].unique()),
                                       default=sorted(raw_df["InternetService"].unique()))
        pick_tenure = f3.slider("Rentang tenure (bulan)", 0, 72, (0, 72))
        view = raw_df[
            raw_df["Contract"].isin(pick_contract)
            & raw_df["InternetService"].isin(pick_internet)
            & raw_df["tenure"].between(*pick_tenure)
        ]
        st.caption(f"Menampilkan **{len(view):,}** dari {len(raw_df):,} baris 🐾")
        st.dataframe(view, width="stretch", height=320, hide_index=True)
        st.download_button("⬇️ Unduh data terfilter", view.to_csv(index=False).encode("utf-8"),
                           "data_terfilter.csv", "text/csv")

# ════════════════════════════════════════════════════════════════
# 📊 TAB 2: EKSPLORASI DATA
# ════════════════════════════════════════════════════════════════
with tabs[1]:
    if df is None:
        st.info("🐱 Dataset CSV dibutuhkan untuk eksplorasi data.")
    else:
        eda = df.assign(Status=df["Churn"].map({0: "Bertahan", 1: "Churn"}))

        section("📈 Fitur Numerik vs Churn")
        num_pick = st.selectbox("Pilih fitur numerik", ["tenure", "MonthlyCharges", "TotalCharges"])
        a, b = st.columns(2)
        with a:
            fig = px.histogram(eda, x=num_pick, color="Status", nbins=35, barmode="overlay",
                               opacity=0.75, color_discrete_map=CHURN_COLORS,
                               title=f"📊 Distribusi {num_pick}")
            show(fig)
        with b:
            fig = px.box(eda, x="Status", y=num_pick, color="Status", points=False,
                         color_discrete_map=CHURN_COLORS, title=f"📦 Boxplot {num_pick}")
            fig.update_layout(showlegend=False)
            show(fig)

        section("🧩 Fitur Kategorikal vs Churn")
        cat_pick = st.selectbox("Pilih fitur kategorikal", CAT_COLS + ["SeniorCitizen"],
                                index=CAT_COLS.index("Contract"))
        a, b = st.columns(2)
        with a:
            rate = eda.groupby(cat_pick)["Churn"].mean().sort_values(ascending=False).reset_index()
            fig = px.bar(rate, x="Churn", y=cat_pick, orientation="h", text_auto=".1%",
                         color="Churn", color_continuous_scale=PASTEL_SCALE,
                         title=f"💔 Churn Rate per {cat_pick}")
            fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%",
                              yaxis=dict(type="category"))
            show(fig)
        with b:
            cnt = eda.groupby([cat_pick, "Status"]).size().reset_index(name="Jumlah")
            fig = px.bar(cnt, x=cat_pick, y="Jumlah", color="Status", barmode="group",
                         color_discrete_map=CHURN_COLORS, title=f"👥 Jumlah Pelanggan per {cat_pick}")
            fig.update_layout(xaxis=dict(type="category"))
            show(fig)

        section("⏳ Churn Berdasarkan Kelompok Tenure")
        bins = [-1, 6, 12, 24, 36, 48, 60, 72]
        labels = ["0-6", "7-12", "13-24", "25-36", "37-48", "49-60", "61-72"]
        eda["TenureGroup"] = pd.cut(eda["tenure"], bins=bins, labels=labels)
        tg = eda.groupby("TenureGroup", observed=False)["Churn"].mean().reset_index()
        fig = px.line(tg, x="TenureGroup", y="Churn", markers=True, text=tg["Churn"].map("{:.0%}".format),
                      title="📉 Semakin lama berlangganan, semakin kecil peluang churn")
        fig.update_traces(line=dict(color=PINK_DARK, width=4),
                          marker=dict(size=14, color=BLUE, line=dict(color="white", width=2)),
                          textposition="top center")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Tenure (bulan)", yaxis_title="Churn rate")
        show(fig)

        a, b = st.columns(2)
        with a:
            section("🎁 Jumlah Add-on vs Churn")
            eda["JumlahAddon"] = (eda[ADDONS] == "Yes").sum(axis=1)
            ad = eda.groupby("JumlahAddon")["Churn"].agg(["mean", "size"]).reset_index()
            fig = px.bar(ad, x="JumlahAddon", y="mean", text_auto=".0%",
                         hover_data={"size": True}, color_discrete_sequence=[LAVENDER],
                         title="Semakin banyak add-on, semakin setia? 🐾")
            fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Churn rate",
                              xaxis_title="Jumlah layanan tambahan")
            show(fig)
        with b:
            section("🔥 Korelasi Fitur Numerik")
            corr = df[NUM_COLS + ["Churn"]].corr().round(2)
            fig = px.imshow(corr, text_auto=True, color_continuous_scale=PASTEL_SCALE,
                            zmin=-1, zmax=1, title="Heatmap Korelasi")
            show(fig)

        section("🫧 Tenure vs Biaya Bulanan")
        sample = eda.sample(min(1500, len(eda)), random_state=RANDOM_STATE)
        fig = px.scatter(sample, x="tenure", y="MonthlyCharges", color="Status", opacity=0.7,
                         color_discrete_map=CHURN_COLORS, hover_data=["Contract", "InternetService"],
                         title="Pelanggan churn banyak berada di tenure rendah & biaya tinggi")
        fig.update_traces(marker=dict(size=8, line=dict(color="white", width=1)))
        show(fig, 420)

        with st.expander("📋 Statistik deskriptif"):
            st.dataframe(df[NUM_COLS].describe().T.round(2), width="stretch")
        with st.expander("🧼 Kualitas data"):
            miss = raw_df.replace(" ", np.nan).isna().sum()
            st.write(f"- Baris duplikat: **{raw_df.duplicated().sum()}**")
            st.write(f"- Nilai kosong `TotalCharges`: **{int(df['TotalCharges'].isna().sum())}** "
                     "(pelanggan dengan tenure 0, diisi median di dalam pipeline)")
            st.dataframe(miss[miss > 0].rename("Jumlah kosong"), width="stretch")

# ════════════════════════════════════════════════════════════════
# 🔮 TAB 3: PREDIKSI SATU PELANGGAN
# ════════════════════════════════════════════════════════════════
with tabs[2]:
    section("🔮 Prediksi Satu Pelanggan",
            f"Model aktif: **{model_name}**, ambang batas **{threshold:.2f}**. Ubah di sidebar 🐱")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### 👤 Profil")
        gender = st.selectbox("Jenis kelamin", ["Female", "Male"])
        senior = st.selectbox("Lansia (≥ 65 tahun)", ["Tidak", "Ya"])
        partner = st.selectbox("Punya pasangan", ["Yes", "No"])
        dependents = st.selectbox("Punya tanggungan", ["No", "Yes"])
        tenure = st.slider("Lama berlangganan (bulan)", 0, 72, 5)
    with c2:
        st.markdown("##### 📶 Layanan")
        phone = st.selectbox("Layanan telepon", ["Yes", "No"])
        multiple = st.selectbox("Multiple lines",
                                ["No", "Yes"] if phone == "Yes" else ["No phone service"])
        internet = st.selectbox("Layanan internet", ["Fiber optic", "DSL", "No"])
        if internet == "No":
            st.info("🐾 Tanpa internet, add-on tidak tersedia.")
            addon_vals = {k: "No internet service" for k in ADDONS}
        else:
            chosen = st.multiselect("Add-on yang aktif", ADDONS, default=["StreamingTV"])
            addon_vals = {k: ("Yes" if k in chosen else "No") for k in ADDONS}
    with c3:
        st.markdown("##### 🧾 Kontrak & Tagihan")
        contract = st.selectbox("Jenis kontrak", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Metode pembayaran", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.number_input("Biaya bulanan ($)", 0.0, 200.0, 85.0, 0.5)
        auto_total = st.checkbox("Hitung total otomatis (biaya × tenure)", value=True)
        if auto_total:
            total = round(monthly * tenure, 2)
            st.caption(f"Total biaya: **${total:,.2f}**")
        else:
            total = st.number_input("Total biaya ($)", 0.0, 20000.0, float(monthly * tenure), 1.0)

    predict_clicked = st.button("🔮 Prediksi Sekarang", width="stretch")

    if predict_clicked:
        customer = {
            "gender": gender, "SeniorCitizen": int(senior == "Ya"), "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multiple, "InternetService": internet, **addon_vals,
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": total,
        }
        row = pd.DataFrame([customer])[FEATURES]
        proba = float(model.predict_proba(row)[0, 1])
        level, color = risk_level(proba)
        churn = proba >= threshold

        st.markdown("---")
        g, info = st.columns([1.1, 1])
        with g:
            show(gauge(proba, threshold), 300)
        with info:
            m1, m2 = st.columns(2)
            m1.metric("Probabilitas churn", f"{proba:.1%}")
            m2.metric("Tingkat risiko", level)
            st.markdown(f'<div class="cute-card"><h4>📶 Sinyal loyalitas</h4>{signal_html(1 - proba)}'
                        f' &nbsp; {(1 - proba):.0%}</div>', unsafe_allow_html=True)
            if churn:
                cute_card("🙀 Hati-hati!",
                          "<p>Pelanggan ini <b>berisiko berhenti berlangganan</b>. "
                          "Segera lakukan tindakan retensi ya 💌</p>")
            else:
                cute_card("😺 Aman!",
                          "<p>Pelanggan ini <b>diprediksi tetap berlangganan</b>. "
                          "Pertahankan kualitas layanan 📶</p>", "blue")

        a, b = st.columns(2)
        with a:
            section("🤝 Pendapat Ketiga Model")
            opinions = pd.DataFrame({
                "Model": list(models.keys()),
                "Probabilitas": [float(m.predict_proba(row)[0, 1]) for m in models.values()],
            })
            fig = px.bar(opinions, x="Probabilitas", y="Model", orientation="h", text_auto=".1%",
                         color="Model", color_discrete_sequence=[PINK, BLUE, LAVENDER])
            fig.add_vline(x=threshold, line_dash="dash", line_color=TEXT,
                          annotation_text="ambang batas")
            fig.update_layout(showlegend=False, xaxis_range=[0, 1], xaxis_tickformat=".0%")
            show(fig, 280)
        with b:
            section("🔍 Faktor Penentu Prediksi Ini")
            lr = models.get("Logistic Regression")
            try:
                x = lr.named_steps["prep"].transform(row)
                x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
                names = [pretty_feature(n) for n in lr.named_steps["prep"].get_feature_names_out()]
                contrib = pd.Series(x[0] * lr.named_steps["model"].coef_[0], index=names)
                contrib = contrib[contrib != 0]
                top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
                cdf = top.reset_index()
                cdf.columns = ["Fitur", "Kontribusi"]
                cdf["Arah"] = np.where(cdf["Kontribusi"] > 0, "Menaikkan risiko", "Menurunkan risiko")
                fig = px.bar(cdf, x="Kontribusi", y="Fitur", orientation="h", color="Arah",
                             color_discrete_map={"Menaikkan risiko": PINK_DARK,
                                                 "Menurunkan risiko": BLUE_DARK})
                fig.update_layout(legend_title=None, yaxis_title=None)
                show(fig, 280)
                st.caption("Berdasarkan koefisien Logistic Regression × nilai fitur pelanggan.")
            except Exception:
                st.caption("Analisis kontribusi hanya tersedia untuk Logistic Regression.")

        tips = retention_tips(customer)
        if churn and tips:
            section("💌 Saran Retensi")
            cols = st.columns(2)
            for i, t in enumerate(tips):
                with cols[i % 2]:
                    cute_card("💡 Saran " + str(i + 1), f"<p>{t.replace('**', '')}</p>",
                              "" if i % 2 == 0 else "blue")

        result = row.assign(Model=model_name, Probabilitas_Churn=round(proba, 4),
                            Prediksi="Churn" if churn else "Bertahan")
        st.download_button("⬇️ Simpan hasil prediksi", result.to_csv(index=False).encode("utf-8"),
                           "prediksi_pelanggan.csv", "text/csv")

# ════════════════════════════════════════════════════════════════
# 📂 TAB 4: PREDIKSI MASSAL
# ════════════════════════════════════════════════════════════════
with tabs[3]:
    section("📂 Prediksi Banyak Pelanggan Sekaligus",
            "Upload CSV dengan kolom yang sama seperti dataset Telco. "
            "Kolom `customerID` & `Churn` boleh ada; jika `Churn` ada, akurasi akan dihitung otomatis 🐾")

    template = pd.DataFrame([
        {"customerID": "0001-KITTY", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
         "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
         "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
         "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
         "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
         "PaymentMethod": "Electronic check", "MonthlyCharges": 89.5, "TotalCharges": 179.0},
        {"customerID": "0002-BLOOM", "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes",
         "Dependents": "Yes", "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
         "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
         "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
         "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
         "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 70.0, "TotalCharges": 4200.0},
    ])
    a, b = st.columns(2)
    a.download_button("📄 Unduh template CSV", template.to_csv(index=False).encode("utf-8"),
                      "template_pelanggan.csv", "text/csv", width="stretch")
    use_sample = b.button("🐱 Coba pakai 200 data contoh dari dataset", width="stretch",
                          disabled=raw_df is None)
    if use_sample:
        st.session_state["batch_sample"] = True

    uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
    batch = None
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"🙀 File tidak bisa dibaca: {e}")
    elif st.session_state.get("batch_sample") and raw_df is not None:
        batch = raw_df.sample(200, random_state=7).reset_index(drop=True)
        st.caption("Menggunakan 200 data contoh dari dataset 📂")

    if batch is not None:
        missing = [c for c in FEATURES if c not in batch.columns]
        if missing:
            st.error("🙀 Kolom berikut belum ada: " + ", ".join(missing))
        else:
            clean = clean_data(batch)
            probs = model.predict_proba(clean[FEATURES])[:, 1]
            out = batch.copy()
            out["Probabilitas_Churn"] = probs.round(4)
            out["Prediksi"] = np.where(probs >= threshold, "Churn", "Bertahan")
            out["Risiko"] = [risk_level(p)[0] for p in probs]

            n_churn = int((probs >= threshold).sum())
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("👥 Jumlah data", f"{len(out):,}")
            m2.metric("🙀 Diprediksi churn", f"{n_churn:,}")
            m3.metric("📊 Persentase churn", f"{n_churn / len(out):.1%}")
            m4.metric("💸 Hilang/Bulan",
                      f"${clean.loc[probs >= threshold, 'MonthlyCharges'].sum():,.0f}")

            if "Churn" in clean.columns and clean["Churn"].notna().all():
                y_true = clean["Churn"].astype(int)
                y_hat = (probs >= threshold).astype(int)
                st.success(
                    f"🎯 File berisi label asli. Accuracy **{accuracy_score(y_true, y_hat):.2%}**, "
                    f"F1 **{f1_score(y_true, y_hat, zero_division=0):.3f}**")

            a, b = st.columns(2)
            with a:
                rc = out["Risiko"].value_counts().reset_index()
                rc.columns = ["Risiko", "Jumlah"]
                fig = px.pie(rc, names="Risiko", values="Jumlah", hole=0.5, color="Risiko",
                             color_discrete_map={"Rendah 📶": BLUE, "Sedang 📳": LAVENDER,
                                                 "Tinggi 📵": PINK_DARK},
                             title="🥧 Sebaran Tingkat Risiko")
                fig.update_traces(marker=dict(line=dict(color="white", width=3)))
                show(fig)
            with b:
                fig = px.histogram(out, x="Probabilitas_Churn", nbins=25,
                                   color_discrete_sequence=[PINK], title="📊 Distribusi Probabilitas")
                fig.add_vline(x=threshold, line_dash="dash", line_color=BLUE_DARK,
                              annotation_text="ambang batas")
                show(fig)

            section("🏆 10 Pelanggan Paling Berisiko")
            show_cols = (["customerID"] if "customerID" in out else []) + [
                "tenure", "Contract", "InternetService", "MonthlyCharges",
                "Probabilitas_Churn", "Risiko"]
            st.dataframe(
                out.nlargest(10, "Probabilitas_Churn")[show_cols], width="stretch", hide_index=True,
                column_config={"Probabilitas_Churn": st.column_config.ProgressColumn(
                    "Probabilitas Churn", min_value=0.0, max_value=1.0, format="%.2f")},
            )

            section("📋 Semua Hasil")
            only = st.toggle("Tampilkan hanya yang diprediksi churn 🙀")
            table = out[out["Prediksi"] == "Churn"] if only else out
            st.dataframe(
                table.sort_values("Probabilitas_Churn", ascending=False),
                width="stretch", hide_index=True, height=360,
                column_config={"Probabilitas_Churn": st.column_config.ProgressColumn(
                    "Probabilitas Churn", min_value=0.0, max_value=1.0, format="%.2f")},
            )
            st.download_button("⬇️ Unduh semua hasil", out.to_csv(index=False).encode("utf-8"),
                               "hasil_prediksi_churn.csv", "text/csv")

# ════════════════════════════════════════════════════════════════
# 🧪 TAB 5: PERFORMA MODEL
# ════════════════════════════════════════════════════════════════
with tabs[4]:
    evaluation = evaluate_all(id(bundle))
    if evaluation is None:
        st.info("🐱 Dataset CSV dibutuhkan untuk mengevaluasi model.")
    else:
        metrics_df, curves, probas, y_test = evaluation
        section("🏅 Perbandingan Model pada Test Set",
                "20% data (stratified), ambang batas 0.5. Model dilatih pada 80% data sisanya.")
        best = metrics_df.loc[metrics_df["F1"].idxmax(), "Model"]
        st.markdown(f'<span class="badge pink">👑 F1 terbaik: {best}</span>', unsafe_allow_html=True)
        st.dataframe(metrics_df.set_index("Model").round(4), width="stretch")

        a, b = st.columns(2)
        with a:
            long = metrics_df.melt(id_vars="Model", var_name="Metrik", value_name="Skor")
            fig = px.bar(long, x="Metrik", y="Skor", color="Model", barmode="group",
                         color_discrete_sequence=[PINK, BLUE, LAVENDER],
                         title="📊 Skor Tiap Metrik")
            fig.update_layout(yaxis_range=[0, 1])
            show(fig)
        with b:
            fig = go.Figure()
            for (name, (fpr, tpr)), color in zip(curves.items(), [PINK_DARK, BLUE_DARK, LAVENDER]):
                auc = metrics_df.set_index("Model").loc[name, "ROC-AUC"]
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} ({auc:.3f})",
                                         line=dict(color=color, width=3)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak",
                                     line=dict(color="#C9C3D6", dash="dash")))
            fig.update_layout(title="🌈 ROC Curve", xaxis_title="False Positive Rate",
                              yaxis_title="True Positive Rate")
            show(fig)

        section(f"🔎 Detail Model: {model_name}", "Ikuti ambang batas di sidebar.")
        proba = probas[model_name]
        pred = (proba >= threshold).astype(int)
        a, b = st.columns(2)
        with a:
            cm = confusion_matrix(y_test, pred)
            fig = px.imshow(cm, text_auto=True, color_continuous_scale=PASTEL_SCALE,
                            x=["Bertahan", "Churn"], y=["Bertahan", "Churn"],
                            labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                            title=f"🧩 Confusion Matrix (threshold {threshold:.2f})")
            fig.update_traces(textfont_size=20)
            show(fig)
            tn, fp, fn, tp = cm.ravel()
            st.caption(f"✅ Churn tertangkap: **{tp}** · ❌ Churn terlewat: **{fn}** · "
                       f"⚠️ Salah alarm: **{fp}** · ✅ Bertahan benar: **{tn}**")
        with b:
            ths = np.linspace(0.05, 0.95, 19)
            rows = []
            for t in ths:
                p = (proba >= t).astype(int)
                rows.append({"Threshold": t,
                             "Precision": precision_score(y_test, p, zero_division=0),
                             "Recall": recall_score(y_test, p, zero_division=0),
                             "F1": f1_score(y_test, p, zero_division=0)})
            tdf = pd.DataFrame(rows).melt(id_vars="Threshold", var_name="Metrik", value_name="Skor")
            fig = px.line(tdf, x="Threshold", y="Skor", color="Metrik", markers=True,
                          color_discrete_sequence=[BLUE_DARK, PINK_DARK, LAVENDER],
                          title="🎚️ Pengaruh Ambang Batas")
            fig.add_vline(x=threshold, line_dash="dash", line_color=TEXT)
            show(fig)

        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("Accuracy", f"{accuracy_score(y_test, pred):.3f}")
        pm2.metric("Precision", f"{precision_score(y_test, pred, zero_division=0):.3f}")
        pm3.metric("Recall", f"{recall_score(y_test, pred, zero_division=0):.3f}")
        pm4.metric("F1", f"{f1_score(y_test, pred, zero_division=0):.3f}")

        section("📓 Hasil Cross-Validation dari Notebook", "5-fold Stratified CV pada data training.")
        st.dataframe(NOTEBOOK_CV.set_index("Model"), width="stretch")
        cute_card("📞 Kenapa Logistic Regression yang dipilih?",
                  "<p>ROC-AUC-nya hampir sama dengan Gradient Boosting, tetapi <b>F1 & Recall lebih tinggi</b> "
                  "(lebih banyak pelanggan churn yang tertangkap), <b>mudah dijelaskan</b> lewat koefisien, "
                  "dan <b>ringan</b>. Hasil tuning GridSearchCV: <code>C = 10</code>, "
                  "CV ROC-AUC 0.8462; di test set: Accuracy 0.7402 · F1 0.6155 · ROC-AUC 0.8406.</p>")

# ════════════════════════════════════════════════════════════════
# 💡 TAB 6: INSIGHT & REKOMENDASI
# ════════════════════════════════════════════════════════════════
with tabs[5]:
    section("🧠 Fitur yang Paling Berpengaruh")
    imp_model = st.radio("Lihat berdasarkan model", list(models.keys()), horizontal=True)
    imp = feature_importance(models[imp_model])
    if imp is None:
        st.caption("Feature importance tidak tersedia untuk model ini.")
    else:
        if imp_model == "Logistic Regression":
            top = pd.concat([imp.sort_values().head(8), imp.sort_values().tail(8)])
            idf = top.reset_index()
            idf.columns = ["Fitur", "Koefisien"]
            idf["Arah"] = np.where(idf["Koefisien"] > 0, "Menaikkan churn 🙀", "Menurunkan churn 😺")
            fig = px.bar(idf, x="Koefisien", y="Fitur", orientation="h", color="Arah",
                         color_discrete_map={"Menaikkan churn 🙀": PINK_DARK,
                                             "Menurunkan churn 😺": BLUE_DARK},
                         title="Koefisien Logistic Regression (8 teratas & terbawah)")
            fig.update_layout(legend_title=None, yaxis_title=None)
        else:
            top = imp.sort_values().tail(15)
            idf = top.reset_index()
            idf.columns = ["Fitur", "Importance"]
            fig = px.bar(idf, x="Importance", y="Fitur", orientation="h", color="Importance",
                         color_continuous_scale=PASTEL_SCALE,
                         title=f"15 Fitur Terpenting ({imp_model})")
            fig.update_layout(coloraxis_showscale=False, yaxis_title=None)
        show(fig, 520)

    section("📡 Insight Utama")
    if df is not None:
        def rate(col, val):
            return df.loc[df[col] == val, "Churn"].mean()
        insights = [
            ("📝 Kontrak bulanan", f"Churn rate {rate('Contract', 'Month-to-month'):.0%} vs "
                                  f"{rate('Contract', 'Two year'):.0%} untuk kontrak 2 tahun."),
            ("⏳ Pelanggan baru", f"Tenure ≤ 12 bulan churn {df.loc[df['tenure'] <= 12, 'Churn'].mean():.0%}."),
            ("📶 Fiber optic", f"Churn rate {rate('InternetService', 'Fiber optic'):.0%} vs "
                               f"{rate('InternetService', 'DSL'):.0%} untuk DSL."),
            ("💳 Electronic check", f"Churn rate {rate('PaymentMethod', 'Electronic check'):.0%}, "
                                    "tertinggi di antara metode pembayaran."),
            ("🛠️ Tech Support", f"Tanpa Tech Support {rate('TechSupport', 'No'):.0%} vs "
                                f"dengan Tech Support {rate('TechSupport', 'Yes'):.0%}."),
            ("👵 Lansia", f"Senior citizen churn {rate('SeniorCitizen', 1):.0%} vs "
                          f"non-senior {rate('SeniorCitizen', 0):.0%}."),
        ]
    else:
        insights = [
            ("📝 Kontrak bulanan", "Pelanggan kontrak month-to-month paling banyak churn."),
            ("⏳ Pelanggan baru", "Tenure rendah berarti risiko churn lebih tinggi."),
            ("📶 Fiber optic", "Pengguna fiber optic lebih sering churn."),
            ("💳 Electronic check", "Pembayar electronic check memiliki churn tinggi."),
            ("🛠️ Tech Support", "Pelanggan dengan tech support lebih setia."),
            ("👵 Lansia", "Senior citizen sedikit lebih rentan churn."),
        ]
    cols = st.columns(3)
    for i, (t, body) in enumerate(insights):
        with cols[i % 3]:
            cute_card(t, f"<p>{body}</p>", "" if i % 2 == 0 else "blue")

    section("💌 Rekomendasi Bisnis")
    recs = [
        ("🎁 Program Kontrak Panjang", "Diskon / bonus kuota bagi pelanggan bulanan yang pindah ke kontrak 1–2 tahun."),
        ("🌱 Onboarding Pelanggan Baru", "Sapa pelanggan di 6 bulan pertama: welcome call, tutorial, dan voucher."),
        ("🛠️ Bundling Add-on", "Paket hemat Tech Support + Online Security untuk pengguna internet."),
        ("💳 Insentif Autopay", "Cashback kecil untuk yang beralih dari electronic check ke pembayaran otomatis."),
        ("📶 Audit Fiber Optic", "Survei kepuasan & evaluasi harga paket fiber optic."),
        ("🎯 Kampanye Tertarget", "Gunakan tab Prediksi Massal untuk menyusun daftar pelanggan berisiko tinggi."),
    ]
    cols = st.columns(3)
    for i, (t, body) in enumerate(recs):
        with cols[i % 3]:
            cute_card(t, f"<p>{body}</p>", "blue" if i % 2 == 0 else "")

# ════════════════════════════════════════════════════════════════
# 🧩 TAB 7: SEGMENTASI PELANGGAN (CLUSTERING)
# ════════════════════════════════════════════════════════════════
with tabs[6]:
    section("🧩 Segmentasi Pelanggan dengan Clustering",
            "Pelanggan dikelompokkan berdasarkan kemiripan profil. Kolom `Churn` tidak ikut dipakai "
            "untuk membentuk cluster, tapi hanya untuk membaca risiko tiap segmen setelahnya 📶")
    if df is None:
        st.info("🐱 Dataset CSV dibutuhkan untuk clustering.")
    else:
        with st.expander("⚙️ Pengaturan Clustering", expanded=True):
            a, b = st.columns([1.4, 1])
            algo = a.radio("Algoritma", list(CLUSTER_ALGOS.keys()), horizontal=True, key="cl_algo")
            a.caption(f"ℹ️ {CLUSTER_ALGOS[algo]}")
            k = b.slider("Jumlah cluster (k)", 2, 8, 4, key="cl_k")
            c, d = st.columns([2, 1])
            cl_cats = c.multiselect("Atribut kategorikal yang dipakai", CLUSTER_CAT_OPTIONS,
                                    default=CLUSTER_CAT_DEFAULT, key="cl_cats")
            hi = min(4000, len(df), 3000 if algo == "K-Medoids" else 4000)
            lo = min(500, hi)
            if hi - lo < 100:
                n_sample = hi
                d.caption(f"👥 Memakai seluruh {n_sample} pelanggan")
            else:
                n_sample = d.slider("Jumlah sampel", lo, hi, min(2000, hi), 100, key=f"cl_n_{hi}",
                                    help="Sampel agar proses cepat. K-Medoids maksimal 3000 karena "
                                         "menghitung jarak antar semua pasangan pelanggan.")
            cl_seed = int(d.number_input("Seed", 0, 9999, RANDOM_STATE, key="cl_seed"))
            st.caption("🔢 Atribut numerik " + ", ".join(CLUSTER_NUM) +
                       " selalu dipakai (pada K-Modes diubah dulu menjadi kategori/bin).")

        cdf = cluster_sample(df, n_sample, cl_seed)
        with st.spinner(f"📡 Mengelompokkan pelanggan dengan {algo}..."):
            labels, cost, center, secs = run_cluster(algo, k, cdf, tuple(cl_cats), cl_seed)
        sil = safe_silhouette(cdf, cl_cats, labels)
        cdf["Segmen"] = [f"Segmen {i + 1}" for i in labels]
        seg_colors = {f"Segmen {i + 1}": SEGMENT_COLORS[i % len(SEGMENT_COLORS)] for i in range(k)}

        prof = cdf.groupby("Segmen").agg(
            Jumlah=("Churn", "size"), ChurnRate=("Churn", "mean"), Tenure=("tenure", "mean"),
            Tagihan=("MonthlyCharges", "mean"), Total=("TotalCharges", "mean"))
        personas = segment_personas(prof)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🧠 Algoritma", algo)
        m2.metric("🎯 Silhouette", f"{sil:.3f}")
        m3.metric("📉 Cost", f"{cost:,.0f}")
        m4.metric("⏱️ Waktu", f"{secs:.2f} s")
        st.caption("Silhouette (−1 sampai 1, makin tinggi makin terpisah) dihitung di ruang yang sama untuk "
                   "keempat algoritma (numerik terstandardisasi + one-hot) supaya adil dibandingkan. "
                   "Cost adalah fungsi objektif tiap algoritma.")

        section("📇 Kartu Segmen")
        order = prof.sort_values("ChurnRate", ascending=False)
        cols = st.columns(min(k, 4))
        for i, (seg, r) in enumerate(order.iterrows()):
            tags = " · ".join(str(cdf.loc[cdf["Segmen"] == seg, c].mode().iat[0]) for c in cl_cats[:3])
            body = (f"<p><b>{r['ChurnRate']:.0%}</b> churn &nbsp; {signal_html(1 - r['ChurnRate'])}<br>"
                    f"👥 {int(r['Jumlah'])} pelanggan ({r['Jumlah'] / len(cdf):.0%})<br>"
                    f"⏳ {r['Tenure']:.0f} bln · 💵 ${r['Tagihan']:.0f}/bln"
                    + (f"<br>🏷️ {tags}" if tags else "") + "</p>")
            with cols[i % len(cols)]:
                cute_card(f"{seg} · {personas[seg]}", body, "blue" if i == 0 else "")

        a, b = st.columns([1.35, 1])
        with a:
            coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(mixed_matrix(cdf, cl_cats))
            viz = cdf.assign(PC1=coords[:, 0], PC2=coords[:, 1],
                             Status=cdf["Churn"].map({0: "Bertahan", 1: "Churn"}))
            fig = px.scatter(viz, x="PC1", y="PC2", color="Segmen", symbol="Status",
                             color_discrete_map=seg_colors,
                             symbol_map={"Bertahan": "circle", "Churn": "diamond"},
                             category_orders={"Segmen": sorted(seg_colors)},
                             hover_data=["tenure", "MonthlyCharges", "Contract"],
                             title="🗺️ Peta Segmen (PCA 2D)")
            fig.update_traces(marker=dict(size=7, opacity=0.8, line=dict(color="white", width=0.5)))
            if algo == "K-Medoids" and center:
                fig.add_scatter(x=coords[center, 0], y=coords[center, 1], mode="markers", name="⭐ Medoid",
                                marker=dict(symbol="star", size=20, color=SUN, line=dict(color=NAVY, width=2)))
            show(fig, 460)
        with b:
            rr = prof.reset_index()
            fig = px.bar(rr, x="Segmen", y="ChurnRate", color="Segmen", text_auto=".0%",
                         color_discrete_map=seg_colors, title="📵 Churn Rate per Segmen")
            fig.add_hline(y=cdf["Churn"].mean(), line_dash="dash", line_color=NAVY,
                          annotation_text="rata-rata")
            fig.update_layout(showlegend=False, yaxis_tickformat=".0%")
            show(fig, 460)

        a, b = st.columns(2)
        with a:
            heat = prof[["Tenure", "Tagihan", "Total", "ChurnRate"]]
            z = (heat - heat.mean()) / heat.std(ddof=0).replace(0, 1)
            fig = px.imshow(z.T, text_auto=".1f", color_continuous_scale=PASTEL_SCALE, aspect="auto",
                            labels=dict(color="z-score"),
                            title="🌡️ Sidik Jari Segmen (z-score rata-rata)")
            fig.update_yaxes(ticktext=["Tenure", "Tagihan/bln", "Total tagihan", "Churn rate"],
                             tickvals=list(range(4)))
            show(fig, 400)
        with b:
            num_pick2 = st.selectbox("Sebaran atribut numerik per segmen", CLUSTER_NUM, key="cl_num")
            fig = px.box(cdf, x="Segmen", y=num_pick2, color="Segmen", color_discrete_map=seg_colors,
                         category_orders={"Segmen": sorted(seg_colors)}, points=False,
                         title=f"📦 {num_pick2} per Segmen")
            fig.update_layout(showlegend=False)
            show(fig, 330)

        attr = st.selectbox("🧩 Komposisi segmen berdasarkan", cl_cats or ["Contract"], key="cl_attr")
        comp = (cdf.groupby(["Segmen", attr]).size() / cdf.groupby("Segmen").size()).reset_index(name="Porsi")
        comp[attr] = comp[attr].astype(str)
        fig = px.bar(comp, y="Segmen", x="Porsi", color=attr, orientation="h", text_auto=".0%",
                     color_discrete_sequence=PASTEL_SEQ, title=f"Komposisi {attr} di tiap segmen")
        fig.update_layout(xaxis_tickformat=".0%", barmode="stack",
                          yaxis=dict(categoryorder="category descending"))
        show(fig, 120 + 55 * k)

        section("📋 Profil Lengkap Segmen")
        table = prof.copy()
        table.insert(0, "Persona", [personas[s_] for s_ in table.index])
        for c in cl_cats:
            table[c] = cdf.groupby("Segmen")[c].agg(lambda s_: s_.mode().iat[0])
        st.dataframe(table.round({"Tenure": 1, "Tagihan": 2, "Total": 0}), width="stretch",
                     column_config={"ChurnRate": st.column_config.ProgressColumn(
                         "Churn Rate", min_value=0.0, max_value=1.0, format="%.2f")})
        if algo == "K-Medoids" and center:
            st.markdown("##### ⭐ Pelanggan Medoid (wakil paling representatif tiap segmen)")
            st.dataframe(cdf.iloc[center][["Segmen"] + CLUSTER_NUM + cl_cats + ["Churn"]],
                         width="stretch", hide_index=True)
        elif algo == "K-Modes" and center:
            st.markdown("##### ⭐ Modus tiap Segmen (nilai yang paling sering muncul)")
            md = pd.DataFrame(center)
            md.insert(0, "Segmen", [f"Segmen {i + 1}" for i in range(len(md))])
            st.dataframe(md, width="stretch", hide_index=True)

        section("📈 Menentukan k & Membandingkan Algoritma")
        a, b = st.columns(2)
        with a:
            if st.button("🔍 Hitung Elbow (k = 2–8)", width="stretch", key="cl_elbow_btn"):
                rows = []
                prog = st.progress(0.0, text="Menghitung...")
                base = cdf.drop(columns=["Segmen"])
                for i, kk in enumerate(range(2, 9)):
                    lab, cst, _, _ = run_cluster(algo, kk, base, tuple(cl_cats), cl_seed)
                    rows.append({"k": kk, "Cost": cst, "Silhouette": safe_silhouette(base, cl_cats, lab)})
                    prog.progress((i + 1) / 7, text=f"k = {kk}")
                prog.empty()
                st.session_state["cl_elbow"] = (algo, pd.DataFrame(rows))
            if st.session_state.get("cl_elbow", (None,))[0] == algo:
                edf = st.session_state["cl_elbow"][1]
                fig = go.Figure()
                fig.add_scatter(x=edf["k"], y=edf["Cost"], mode="lines+markers", name="Cost",
                                line=dict(color=BLUE_DARK, width=3), marker=dict(symbol="square", size=10))
                fig.add_scatter(x=edf["k"], y=edf["Silhouette"], mode="lines+markers", name="Silhouette",
                                yaxis="y2", line=dict(color=PINK_DARK, width=3, dash="dot"))
                fig.update_layout(title=f"📉 Elbow & Silhouette ({algo})", xaxis_title="k",
                                  yaxis=dict(title="Cost"),
                                  yaxis2=dict(title="Silhouette", overlaying="y", side="right", showgrid=False))
                show(fig, 360)
                best = int(edf.loc[edf["Silhouette"].idxmax(), "k"])
                st.caption(f"⭐ Silhouette tertinggi di k = {best}. Lihat juga titik 'siku' pada garis cost.")
        with b:
            if st.button("⚖️ Bandingkan 4 Algoritma", width="stretch", key="cl_cmp_btn"):
                rows = []
                base = cdf.drop(columns=["Segmen"])
                for al in CLUSTER_ALGOS:
                    lab, cst, _, sc = run_cluster(al, k, base, tuple(cl_cats), cl_seed)
                    rates = base.groupby(lab)["Churn"].mean()
                    rows.append({"Algoritma": al, "Silhouette": safe_silhouette(base, cl_cats, lab),
                                 "Selisih churn antar segmen": rates.max() - rates.min(),
                                 "Segmen terkecil": int(np.bincount(lab).min()), "Waktu (s)": sc})
                st.session_state["cl_cmp"] = (k, pd.DataFrame(rows))
            if "cl_cmp" in st.session_state:
                ck, cmp = st.session_state["cl_cmp"]
                long = cmp.melt(id_vars="Algoritma", value_vars=["Silhouette", "Selisih churn antar segmen"],
                                var_name="Skor", value_name="Nilai")
                fig = px.bar(long, x="Algoritma", y="Nilai", color="Skor", barmode="group", text_auto=".2f",
                             color_discrete_sequence=[BLUE_DARK, PINK_DARK],
                             title=f"⚖️ Perbandingan Algoritma (k = {ck})")
                fig.update_traces(textposition="outside", cliponaxis=False)
                show(fig, 360)
                st.dataframe(cmp.round(3), width="stretch", hide_index=True)
                st.caption("Selisih churn antar segmen besar = segmentasi berhasil memisahkan pelanggan "
                           "berisiko & setia, sehingga berguna untuk targeting promo.")

        st.download_button("⬇️ Unduh data + label segmen", cdf.to_csv(index=False).encode("utf-8"),
                           f"segmen_{algo.lower()}_k{k}.csv", "text/csv")

        a, b = st.columns([1.3, 1])
        with a:
            with st.expander("📖 Perbedaan 4 algoritma clustering"):
                st.markdown(
                    "| Algoritma | Tipe data | Pusat cluster | Ukuran jarak |\n|---|---|---|---|\n"
                    "| **K-Means** | numerik | rata-rata (centroid) | Euclidean |\n"
                    "| **K-Medoids** | numerik | pelanggan asli (medoid) | Euclidean, tahan outlier |\n"
                    "| **K-Modes** | kategorikal | modus | jumlah atribut yang berbeda |\n"
                    "| **K-Prototypes** | campuran | centroid + modus | Euclidean + γ × ketidakcocokan |")
        with b:
            cute_card("💡 Cara memakai hasil segmentasi",
                      "<p>Segmen dengan churn tinggi jadi prioritas program retensi. "
                      "Segmen setia bisa ditawari upgrade paket. Gabungkan dengan tab "
                      "<b>Prediksi Massal</b> untuk menyusun daftar target 📞</p>", "blue")

# ════════════════════════════════════════════════════════════════
# 📖 TAB 8: TENTANG
# ════════════════════════════════════════════════════════════════
with tabs[7]:
    a, b = st.columns([1.2, 1])
    with a:
        section("🐱 Tentang Proyek")
        st.markdown(
            "Proyek **end-to-end machine learning** untuk memprediksi *customer churn* pada perusahaan "
            "telekomunikasi. Tujuannya membantu tim bisnis mengenali pelanggan berisiko sejak dini "
            "agar bisa diberi penawaran yang tepat sebelum mereka pergi.\n\n"
            "**Jenis masalah:** klasifikasi biner (Churn = Yes / No)  \n"
            "**Data tidak seimbang:** ±73% bertahan, ±27% churn, sehingga evaluasi memakai **F1** dan "
            "**ROC-AUC**, bukan hanya akurasi."
        )
        section("🛤️ Alur Pipeline")
        steps = [
            ("1️⃣ Load data", "7.043 pelanggan, 21 kolom"),
            ("2️⃣ Cleaning", "TotalCharges ke numerik, hapus customerID, label Churn 1/0"),
            ("3️⃣ EDA", "Distribusi, churn rate per kategori, korelasi"),
            ("4️⃣ Split", "80% train / 20% test, stratified"),
            ("5️⃣ Preprocessing", "Imputasi median / modus, StandardScaler, One-Hot Encoding"),
            ("6️⃣ Cross-validation", "5-fold untuk LR, RF, GB"),
            ("7️⃣ Tuning", "GridSearchCV, C terbaik = 10"),
            ("8️⃣ Evaluasi & Insight", "Test set, confusion matrix, ROC, feature importance"),
        ]
        for t, d in steps:
            st.markdown(f"- **{t}**: {d}")
    with b:
        section("📚 Kamus Data")
        st.dataframe(pd.DataFrame(COLUMN_DICT.items(), columns=["Kolom", "Keterangan"]),
                     width="stretch", hide_index=True, height=560)

    cute_card("📦 Sumber Data",
              '<p><a href="https://www.kaggle.com/datasets/blastchar/telco-customer-churn" '
              'target="_blank">Telco Customer Churn, Kaggle (blastchar)</a>, '
              "dataset sampel IBM.</p>", "blue")

st.markdown('<div class="footer">Dibuat dengan 💙 menggunakan Streamlit · 🐱📞📡</div>',
            unsafe_allow_html=True)
