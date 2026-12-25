"""
Person 8 — Web Application, Integration & Deployment
ECG-Based Multi-Label Cardiac Disease Classification Using Deep Learning

Run:  streamlit run app.py
"""

import io
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from model_integration import (
    CLASSES,
    CLASS_INFO,
    LEAD_NAMES,
    ECGPredictor,
    ECGValidationError,
    generate_sample_ecg,
    parse_uploaded_file,
    validate_and_prepare,
)

st.set_page_config(
    page_title="ECG Cardiac Disease Classification",
    page_icon="🫀",
    layout="wide",
)

CLASS_COLORS = {
    "NORM": "#22c55e",
    "MI": "#ef4444",
    "STTC": "#f59e0b",
    "CD": "#8b5cf6",
    "HYP": "#06b6d4",
}

st.markdown(
    """
    <style>
      /* ===== Animated glowing-heart theme ===== */
      @keyframes gradientFlow {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
      }
      @keyframes heartbeat {
        0%, 100% { transform: scale(1); }
        14% { transform: scale(1.18); }
        28% { transform: scale(1); }
        42% { transform: scale(1.12); }
        60% { transform: scale(1); }
      }
      @keyframes ecgDash {
        to { stroke-dashoffset: -640; }
      }
      @keyframes glowPulse {
        0%, 100% { opacity: .55; transform: scale(1); }
        50% { opacity: .95; transform: scale(1.06); }
      }
      @keyframes floatUp {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
      }
      .stApp {
        background: linear-gradient(125deg, #1b1040 0%, #123a6d 30%,
                    #0e7490 58%, #155e75 78%, #831843 115%);
        background-size: 280% 280%;
        animation: gradientFlow 22s ease infinite;
        color: #f0f9ff;
      }
      .stApp::before {
        content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
        background:
          radial-gradient(560px 380px at 88% 6%, rgba(244,63,94,.42), transparent 65%),
          radial-gradient(640px 460px at 6% 92%, rgba(34,211,238,.34), transparent 65%),
          radial-gradient(420px 320px at 55% 55%, rgba(168,85,247,.26), transparent 65%);
        animation: glowPulse 7s ease-in-out infinite;
      }
      .stApp::after {
        content: "¾4"; position: fixed; right: -3rem; bottom: -6rem;
        font-size: 26rem; line-height: 1; pointer-events: none; z-index: 0;
        color: rgba(244,63,94,.13);
        text-shadow: 0 0 90px rgba(244,63,94,.55), 0 0 160px rgba(244,63,94,.35);
        animation: heartbeat 2.6s ease-in-out infinite;
      }
      [data-testid="stMain"], [data-testid="stSidebar"] { position: relative; z-index: 1; }
      [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(30,16,72,.92), rgba(12,42,84,.92) 55%,
                    rgba(80,18,54,.92)) !important;
        border-right: 1px solid rgba(244,114,182,.45);
        box-shadow: 6px 0 34px rgba(244,63,94,.28);
        backdrop-filter: blur(14px);
      }
      [data-testid="stSidebar"] * { color: #f0f9ff !important; }
      h1, h2, h3 { color: #ffffff !important;
                   text-shadow: 0 2px 18px rgba(34,211,238,.45); }
      p, label, .stCaption, [data-testid="stCaptionContainer"] { color: #e0f2fe !important; }
      .hero {
        position: relative; overflow: hidden;
        background: linear-gradient(120deg, rgba(76,29,149,.78), rgba(14,116,144,.72) 55%,
                    rgba(190,24,93,.72));
        border: 1px solid rgba(125,211,252,.55);
        border-radius: 24px; padding: 30px 34px 22px; color: #fff;
        margin-bottom: 18px; backdrop-filter: blur(12px);
        box-shadow: 0 18px 50px rgba(8,47,73,.55), 0 0 42px rgba(244,63,94,.38),
                    inset 0 1px 0 rgba(255,255,255,.35);
        animation: floatUp .7s ease both;
      }
      .hero::before {
        content: ""; position: absolute; inset: -60% -20% auto auto;
        width: 420px; height: 420px; border-radius: 50%;
        background: radial-gradient(circle, rgba(244,63,94,.55), transparent 65%);
        animation: glowPulse 3.4s ease-in-out infinite;
      }
      .hero h1 { margin: 0 0 8px 0; font-size: 2rem; line-height: 1.25;
                 position: relative; }
      .hero p { margin: 0; opacity: .94; font-size: 1.02rem; position: relative; }
      .hero-heart {
        display: inline-block; font-size: 2.3rem; margin-right: .35rem;
        filter: drop-shadow(0 0 14px rgba(244,63,94,.95))
                drop-shadow(0 0 34px rgba(244,63,94,.65));
        animation: heartbeat 1.9s ease-in-out infinite;
        transform-origin: center;
      }
      .ecg-line { display: block; width: 100%; height: 54px; margin-top: 12px;
                  position: relative; }
      .ecg-line polyline {
        fill: none; stroke: #67e8f9; stroke-width: 3; stroke-linejoin: round;
        stroke-linecap: round; stroke-dasharray: 320 320;
        filter: drop-shadow(0 0 7px rgba(103,232,249,.95))
                drop-shadow(0 0 18px rgba(34,211,238,.7));
        animation: ecgDash 3.2s linear infinite;
      }
      .prob-card {
        border: 1px solid rgba(186,230,253,.35); border-radius: 18px;
        padding: 16px 18px; margin-bottom: 12px; color: #f0f9ff;
        background: linear-gradient(120deg, rgba(255,255,255,.13), rgba(255,255,255,.05));
        backdrop-filter: blur(12px);
        box-shadow: 0 12px 34px rgba(8,47,73,.45), inset 0 1px 0 rgba(255,255,255,.28);
        transition: transform .25s ease, box-shadow .25s ease;
        animation: floatUp .6s ease both;
      }
      .prob-card:hover {
        transform: translateY(-3px) scale(1.005);
        box-shadow: 0 18px 44px rgba(8,47,73,.55), 0 0 28px rgba(103,232,249,.35);
      }
      .prob-head { display:flex; justify-content:space-between; align-items:center; }
      .prob-name { font-weight: 800; font-size: 1.08rem; color: #fff; }
      .prob-sub { opacity: .88; font-size: .86rem; color: #e0f2fe; }
      .prob-val { font-weight: 900; font-size: 1.35rem; color: #fff;
                  text-shadow: 0 0 16px rgba(103,232,249,.8); }
      .bar-bg { height: 14px; border-radius: 999px; margin-top: 11px;
                background: rgba(15,23,42,.55); position: relative;
                box-shadow: inset 0 2px 6px rgba(0,0,0,.5); }
      .bar-fill { height: 14px; border-radius: 999px;
                  box-shadow: 0 0 16px currentColor, 0 0 34px currentColor;
                  transition: width .8s ease; }
      .thr-mark { position:absolute; top:-4px; width:4px; height:22px;
                  background:#ffffff; border-radius:3px;
                  box-shadow: 0 0 10px rgba(255,255,255,.95); }
      .badge { display:inline-block; padding:3px 12px; border-radius:999px;
               font-size:.78rem; font-weight:800; color:#fff; letter-spacing:.04em;
               box-shadow: 0 0 16px currentColor; }
      .stButton > button, .stDownloadButton > button {
        border-radius: 999px !important; border: 1px solid rgba(125,211,252,.7) !important;
        background: linear-gradient(90deg, #0891b2, #7c3aed 55%, #db2777) !important;
        color: #fff !important; font-weight: 800 !important;
        box-shadow: 0 10px 28px rgba(124,58,237,.45), 0 0 22px rgba(219,39,119,.35);
        transition: transform .2s ease, box-shadow .2s ease;
      }
      .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px) scale(1.02);
        box-shadow: 0 14px 34px rgba(124,58,237,.55), 0 0 34px rgba(219,39,119,.55);
      }
      [data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] {
        border-radius: 18px !important;
        border: 1px dashed rgba(103,232,249,.65) !important;
        background: rgba(255,255,255,.09) !important;
        backdrop-filter: blur(10px);
      }
      [data-testid="stAlert"] {
        border-radius: 16px !important; backdrop-filter: blur(10px);
        box-shadow: 0 12px 32px rgba(8,47,73,.4);
        background: linear-gradient(90deg, rgba(6,95,70,.88),
                    rgba(8,116,144,.88)) !important;
        border: 1px solid rgba(110,231,183,.65) !important;
      }
      [data-testid="stAlert"] * { color: #ffffff !important; }
      [data-testid="stAlertContainer"], div[role="alert"] {
        background: linear-gradient(90deg, rgba(6,95,70,.92),
                    rgba(8,116,144,.92)) !important;
        border-radius: 16px !important;
      }
      [data-testid="stAlertContainer"] *, div[role="alert"] * {
        color: #ffffff !important;
      }
      .app-banner {
        border-radius: 16px; padding: 14px 18px; margin: 6px 0 14px;
        color: #ffffff; font-weight: 600; backdrop-filter: blur(10px);
        box-shadow: 0 12px 32px rgba(8,47,73,.45);
        animation: floatUp .6s ease both;
      }
      .app-banner-success {
        background: linear-gradient(90deg, rgba(5,122,85,.92), rgba(8,145,178,.92));
        border: 1px solid rgba(110,231,183,.75);
        box-shadow: 0 12px 32px rgba(8,47,73,.45), 0 0 26px rgba(52,211,153,.45);
      }
      .app-banner-info {
        background: linear-gradient(90deg, rgba(29,78,216,.88), rgba(124,58,237,.88));
        border: 1px solid rgba(147,197,253,.75);
        box-shadow: 0 12px 32px rgba(8,47,73,.45), 0 0 26px rgba(96,165,250,.4);
      }
      [data-baseweb="select"] > div {
        border-radius: 14px !important;
        background: rgba(15,23,42,.55) !important;
        border-color: rgba(103,232,249,.55) !important;
      }
      ::-webkit-scrollbar { width: 10px; }
      ::-webkit-scrollbar-thumb {
        border-radius: 999px;
        background: linear-gradient(180deg, #06b6d4, #8b5cf6, #ec4899);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor() -> ECGPredictor:
    """Load the model once and reuse it across reruns / sessions."""
    return ECGPredictor()


predictor = get_predictor()


def banner(text: str, kind: str = "info") -> None:
    """Glass banner with guaranteed contrast on the glowing theme.

    Streamlit's built-in st.success/st.info keep pale backgrounds that
    clash with this theme's light text, so render our own banner HTML
    (single line, no indentation — Markdown would leak indented HTML).
    """
    st.markdown(
        f'<div class="app-banner app-banner-{kind}">{text}</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- hero ----
st.markdown(
    """
    <div class="hero">
      <h1><span class="hero-heart">🫀</span>ECG-Based Multi-Label Cardiac
      Disease Classification</h1>
      <p>Upload a 10-second, 12-lead ECG recording and the deep-learning model
      estimates the probability of five cardiac categories at the same time:
      <b>NORM · MI · STTC · CD · HYP</b>.</p>
      <svg class="ecg-line" viewBox="0 0 1200 60" preserveAspectRatio="none"
           aria-hidden="true">
        <polyline points="0,32 150,32 185,32 205,14 228,48 248,6 272,32
          430,32 465,32 485,14 508,48 528,6 552,32 710,32 745,32 765,14
          788,48 808,6 832,32 990,32 1025,32 1045,14 1068,48 1088,6 1112,32
          1200,32"/>
      </svg>
    </div>
    """,
    unsafe_allow_html=True,
)

if predictor.mode == "demo":
    st.warning(
        "**Demo mode** — no trained model was found, so the probabilities "
        "below are placeholders for interface testing only. Place this "
        "`person_8/` folder inside the team repo (next to `Cnn_model/`, "
        "`ECG_Preprocessing/` and `evaluation/`), or drop `cnn_best.pth` + "
        "`normalization_stats.npz` + `thresholds.json` into `model_files/`, "
        "then restart the app — no code change needed."
    )
else:
    banner(f"✅ Trained model connected: <b>{predictor.model_name}</b>",
           "success")

for warning in predictor.load_warnings:
    st.warning(warning)

# ------------------------------------------------------------- sidebar ----
with st.sidebar:
    st.header("⚙️ Settings")
    sampling_rate = st.selectbox(
        "Recording sampling rate (Hz)",
        options=[100, 500, 250, 1000],
        index=0,
        help="PTB-XL low-resolution records are 100 Hz; high-resolution are 500 Hz. "
             "The signal is resampled to 100 Hz × 10 s = 1000 samples per lead.",
    )
    st.markdown("**Decision thresholds** (tuned by Person 7 on validation data)")
    thresholds = []
    for cls, default in zip(CLASSES, predictor.thresholds):
        thresholds.append(
            st.slider(f"{cls} threshold", 0.05, 0.95, float(default), 0.01,
                      key=f"thr_{cls}")
        )
    st.divider()
    st.markdown(
        "**Input format**\n\n"
        "- CSV / TXT / NPY file\n"
        "- 12 leads × 10 seconds\n"
        "- Shape `(1000, 12)` at 100 Hz or `(5000, 12)` at 500 Hz\n"
        "- Optional header row with lead names "
        "(`I, II, III, aVR, aVL, aVF, V1–V6`)"
    )
    template = pd.DataFrame(
        generate_sample_ecg(seed=3).T, columns=LEAD_NAMES)
    st.download_button(
        "⬇️ Download sample CSV template",
        data=template.to_csv(index=False).encode(),
        file_name="sample_ecg_template.csv",
        mime="text/csv",
    )

# --------------------------------------------------------------- input ----
st.subheader("1) Upload ECG Recording")
st.caption("12-lead ECG · 10 seconds")

col_upload, col_sample = st.columns([3, 1])
with col_upload:
    uploaded = st.file_uploader(
        "Choose an ECG file (.csv, .txt, .npy)",
        type=["csv", "txt", "npy"],
        label_visibility="collapsed",
    )
with col_sample:
    use_sample = st.button("▶️ Try a sample ECG", width="stretch")

# Real PTB-XL test-set examples with known labels (sample_data/examples.json)
_example_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "sample_data")
try:
    with open(os.path.join(_example_dir, "examples.json"),
              encoding="utf-8") as _fh:
        _examples = json.load(_fh)
except Exception:  # noqa: BLE001 - examples are optional
    _examples = {}
_example_labels = {
    "— none —": None,
    **{f"{name} · true: {', '.join(meta['true_labels'])} "
       f"(PTB-XL ecg_id {meta['ecg_id']})": name
       for name, meta in sorted(_examples.items())},
}
chosen_example = st.selectbox(
    "…or load a real PTB-XL test example with known labels",
    options=list(_example_labels), index=0)

signal = None
source_name = None
input_warnings: list[str] = []
true_labels = None

try:
    if uploaded is not None:
        raw = parse_uploaded_file(uploaded.name, uploaded.getvalue())
        signal, input_warnings = validate_and_prepare(raw, sampling_rate)
        source_name = uploaded.name
    elif _example_labels[chosen_example]:
        _fname = _example_labels[chosen_example]
        with open(os.path.join(_example_dir, _fname), "rb") as _fh:
            raw = parse_uploaded_file(_fname, _fh.read())
        signal, input_warnings = validate_and_prepare(raw, 100)
        source_name = f"{_fname} (real PTB-XL test record)"
        true_labels = _examples[_fname]["true_labels"]
    elif use_sample or st.session_state.get("sample_active"):
        st.session_state["sample_active"] = True
        signal = generate_sample_ecg()
        source_name = "Built-in synthetic sample (not patient data)"
except ECGValidationError as exc:
    st.error(f"❌ Invalid ECG file: {exc}")
    st.info(
        "Expected: 12 leads over 10 seconds — for example a CSV with 12 "
        "numeric columns and 1000 rows (100 Hz) or 5000 rows (500 Hz). "
        "Download the template from the sidebar to see the exact format."
    )

if signal is None:
    banner("👆 Upload an ECG file, or press <b>Try a sample ECG</b> to see "
           "how the results look.", "info")
    with st.expander("ℹ️ About the five classes"):
        for cls in CLASSES:
            en, ar, desc = CLASS_INFO[cls]
            st.markdown(f"**{cls} — {en} ({ar})**: {desc}")
    st.caption(
        "⚠️ Educational / research use only. This application is a university "
        "deep-learning project and is **not** a medical diagnostic tool.")
    st.stop()

for warning in input_warnings:
    st.warning(warning)
st.caption(f"Source: **{source_name}** · shape after preparation: "
           f"12 leads × {signal.shape[1]} samples")
if true_labels:
    banner(f"Known PTB-XL labels for this record: "
           f"<b>{', '.join(true_labels)}</b> — compare with the model's "
           "prediction below. (These examples were never used in training; "
           "they are from the held-out test fold.)", "info")

# ---------------------------------------------------------- ECG plot ------
st.subheader("2) ECG Signal (12 leads)")
fig = make_subplots(rows=6, cols=2, subplot_titles=LEAD_NAMES,
                    vertical_spacing=0.06, horizontal_spacing=0.06)
time_axis = np.arange(signal.shape[1]) / 100.0
for i, lead in enumerate(LEAD_NAMES):
    row, col = divmod(i, 2)
    fig.add_trace(
        go.Scatter(x=time_axis, y=signal[i], mode="lines",
                   line=dict(width=1.5, color="#22d3ee"), name=lead,
                   hovertemplate=f"{lead}<br>t=%{{x:.2f}}s<br>%{{y:.3f}} mV<extra></extra>"),
        row=row + 1, col=col + 1,
    )
fig.update_layout(height=720, showlegend=False,
                  margin=dict(l=30, r=20, t=40, b=30),
                  xaxis_title="Time (s)",
                  paper_bgcolor="rgba(10,25,55,0.35)",
                  plot_bgcolor="rgba(10,25,55,0.35)",
                  font=dict(color="#e0f2fe", size=12))
fig.update_xaxes(title_text="Time (s)", row=6,
                 gridcolor="rgba(186,230,253,0.16)",
                 zerolinecolor="rgba(244,114,182,0.45)")
fig.update_yaxes(gridcolor="rgba(186,230,253,0.16)",
                 zerolinecolor="rgba(244,114,182,0.45)")
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------- prediction ----
st.subheader("3) Predicted Probabilities")
try:
    result = predictor.predict(signal, thresholds=thresholds)
except ECGValidationError as exc:
    st.error(f"❌ Prediction failed: {exc}")
    st.stop()

for warning in result.warnings:
    st.warning(warning)

if result.predicted:
    badges = " ".join(
        f'<span class="badge" style="background:{CLASS_COLORS[c]}">{c}</span>'
        for c in result.predicted
    )
    st.markdown(f"**Predicted class(es)** (probability ≥ threshold): {badges}",
                unsafe_allow_html=True)
else:
    st.markdown("**Predicted class(es):** none reached its threshold.")

st.write("")
for cls in CLASSES:
    prob = result.probabilities[cls]
    thr = result.thresholds[cls]
    en, ar, _ = CLASS_INFO[cls]
    is_predicted = cls in result.predicted
    # NOTE: no leading indentation in this HTML — Markdown would render
    # indented lines as a code block and leak raw tags on screen.
    badge_html = (
        f'<span class="badge" style="background:{CLASS_COLORS[cls]};'
        f'box-shadow:0 0 18px {CLASS_COLORS[cls]}">PREDICTED</span>'
        if is_predicted else ""
    )
    st.markdown(
        f'<div class="prob-card" style="border-left:6px solid {CLASS_COLORS[cls]}">'
        f'<div class="prob-head"><div>'
        f'<span class="prob-name">{cls}</span>'
        f'<span class="prob-sub"> — {en} · {ar}</span> {badge_html}'
        f'</div><div class="prob-val">{prob * 100:.1f}%</div></div>'
        f'<div class="bar-bg">'
        f'<div class="bar-fill" style="width:{prob * 100:.1f}%;'
        f'background:{CLASS_COLORS[cls]};color:{CLASS_COLORS[cls]}"></div>'
        f'<div class="thr-mark" style="left:{thr * 100:.1f}%" '
        f'title="Threshold {thr:.2f}"></div></div>'
        f'<div class="prob-sub">threshold = {thr:.2f} (white mark)</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------- export -----
export = {
    "source": source_name,
    "mode": result.mode,
    "model": result.model_name,
    "probabilities": result.probabilities,
    "thresholds": result.thresholds,
    "predicted_classes": result.predicted,
    "known_true_labels": true_labels,
}
col_json, col_csv = st.columns(2)
with col_json:
    st.download_button(
        "⬇️ Download results (JSON)",
        data=json.dumps(export, indent=2, ensure_ascii=False).encode(),
        file_name="ecg_prediction.json",
        mime="application/json",
        width="stretch",
    )
with col_csv:
    csv_buf = io.StringIO()
    pd.DataFrame(
        [{"class": cls,
          "probability": round(result.probabilities[cls], 4),
          "threshold": result.thresholds[cls],
          "predicted": cls in result.predicted} for cls in CLASSES]
    ).to_csv(csv_buf, index=False)
    st.download_button(
        "⬇️ Download results (CSV)",
        data=csv_buf.getvalue().encode(),
        file_name="ecg_prediction.csv",
        mime="text/csv",
        width="stretch",
    )

with st.expander("ℹ️ About the five classes"):
    for cls in CLASSES:
        en, ar, desc = CLASS_INFO[cls]
        st.markdown(f"**{cls} — {en} ({ar})**: {desc}")

with st.expander("🏆 Why this model? (Person 7 evaluation, validation set)"):
    st.markdown(
        "All four models were compared on the validation fold with per-class "
        "thresholds tuned on validation data only. A patient-level bootstrap "
        "showed their AUPRC differences are **not statistically significant** "
        "(every 95% CI includes 0), so the team selected the **smallest and "
        "fastest** tied model — the 1D CNN — for deployment in this app."
    )
    st.dataframe(
        pd.DataFrame(
            [
                ["1D CNN ✅ selected", 0.7525, 0.7809, 0.9286, 0.8129, "186,693", "2.4 ms"],
                ["ResNet1D", 0.7517, 0.7832, 0.9287, 0.8183, "246,213", "2.6 ms"],
                ["BiLSTM", 0.7543, 0.7856, 0.9271, 0.8164, "2,195,845", "210.3 ms"],
                ["Hybrid (ResNet+BiLSTM+Attention)", 0.7538, 0.7816, 0.9266, 0.8164, "543,045", "5.5 ms"],
            ],
            columns=["Model", "Macro F1", "Micro F1", "AUROC", "AUPRC",
                     "Parameters", "CPU latency / record"],
        ),
        hide_index=True,
        width="stretch",
    )

st.divider()
st.caption(
    "⚠️ **Disclaimer:** Educational / research use only. This application is "
    "part of a university deep-learning project (PTB-XL dataset) and is "
    "**not** a medical diagnostic tool. Results must never replace a "
    "physician's interpretation of an ECG."
)
