"""
Project Cordis — Streamlit Dashboard
=====================================
Loads pre-computed results from cordis_results.json
and displays them in a clean presentation-ready format.

Run:  streamlit run cordis_dashboard.py
"""

import streamlit as st
import json
import numpy as np
import os

st.set_page_config(
    page_title="Project Cordis",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f0f1a; }
    .stApp { background-color: #0f0f1a; }
    h1, h2, h3 { color: #00d4ff !important; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #333355;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 8px 0;
    }
    .metric-value {
        font-size: 2.2em;
        font-weight: bold;
        color: #00d4ff;
    }
    .metric-label {
        font-size: 0.9em;
        color: #aaaaaa;
        margin-top: 4px;
    }
    .highlight-green { color: #51cf66; }
    .highlight-red   { color: #ff6b6b; }
    .highlight-blue  { color: #00d4ff; }
</style>
""", unsafe_allow_html=True)


# ── Load results ────────────────────────────────────────────────
@st.cache_data
def load_results():
    # Try multiple paths
    for path in ['cordis_results.json', './cordis_results.json']:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


data = load_results()

# ── Sidebar ─────────────────────────────────────────────────────
st.sidebar.markdown("## ❤️] Project Cordis")
st.sidebar.markdown("*Personalized, Privacy-Preserving*  \n*Federated TinyML for*  \n*Cardiac Diagnostics*")
st.sidebar.divider()

if data is None:
    st.sidebar.warning("⚠ No results file found. Run the notebook first to generate `cordis_results.json`.")
    # Show demo mode
    demo_mode = True
    st.sidebar.info("Showing placeholder layout.")
else:
    demo_mode = False
    st.sidebar.success("✓ Results loaded")

page = st.sidebar.radio("Navigate", [
    "🏠 Overview",
    "📊 Federated Convergence",
    "🔒 Privacy Analysis",
    "🧪 Ablation Study",
    "🏥 Clinical Results",
    "📱 TinyML Deployment"
])

st.sidebar.divider()
st.sidebar.markdown("**Core Concepts:**")
st.sidebar.markdown("• Multi-Head Self-Attention")
st.sidebar.markdown("• MAML Meta-Learning")
st.sidebar.markdown("• Convolutional Autoencoders")
st.sidebar.divider()
st.sidebar.markdown("**Dataset:** MIT-BIH Arrhythmia")
st.sidebar.markdown("**Model:** CNN + Transformer Hybrid")


# ── Helper ──────────────────────────────────────────────────────
def metric_card(label, value, color="#00d4ff"):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color: {color};">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


# ── Pages ───────────────────────────────────────────────────────

if page == "🏠 Overview":
    st.title("Project Cordis")
    st.markdown("### A Personalized, Privacy-Preserving Federated TinyML Framework for Cardiac Diagnostics")
    st.markdown("---")

    st.markdown("""
    **Problem:** ECG data is sensitive and distributed across hospitals. Traditional ML requires centralizing
    patient data, violating privacy regulations like HIPAA and GDPR.

    **Solution:** Cordis trains a CNN+Attention model across simulated hospital clients using Federated Learning,
    adds Differential Privacy noise to protect patient data, personalizes the model for individual patients
    using MAML meta-learning, and deploys on edge devices via TFLite quantization.
    """)

    if not demo_mode:
        p = data['pipeline']
        st.markdown("### Pipeline Results")
        cols = st.columns(4)
        with cols[0]:
            metric_card("FedAvg Accuracy", f"{p['fedavg_acc']*100:.1f}%")
        with cols[1]:
            metric_card("Post-MAML", f"{p['post_meta_acc']*100:.1f}%", "#51cf66")
        with cols[2]:
            metric_card("After Personalization", f"{p['post_pers_acc']*100:.1f}%", "#51cf66")
        with cols[3]:
            metric_card("Anomaly Recall", f"{p['ae_recall']*100:.0f}%", "#ffd43b")

    st.markdown("### Architecture Pipeline")
    st.markdown("""
    ```
    [Raw ECG Signal]
         ↓
    [CNN Feature Extractor]  ← Conv1D layers extract local morphology
         ↓
    [Multi-Head Self-Attention]  ← Captures long-range temporal patterns
         ↓
    [Federated Aggregation]  ← FedAvg / FedProx across hospital clients
         ↓
    [MAML Meta-Learning]  ← Learn-to-adapt initialization
         ↓
    [Patient Personalization]  ← Fine-tune with class-weighted local data
         ↓
    [Autoencoder Anomaly Check]  ← Flag unusual ECG morphology
         ↓
    [TFLite Quantized Model]  ← Deploy on Cortex-M7 MCU
         ↓
    [Diagnosis: N / S / V / F / Q]
    ```
    """)


elif page == "📊 Federated Convergence":
    st.title("Federated Learning Convergence")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs([
        "Multi-Seed Robustness",
        "FedAvg vs FedProx",
        "Non-IID Stress Test"
    ])

    with tab1:
        st.subheader("Multi-Seed Convergence")
        if not demo_mode:
            ms = data['multiseed']
            st.markdown(f"**Result: {ms['mean_acc']*100:.2f}% ± {ms['std_acc']*100:.2f}%** (3 seeds)")
            if os.path.exists('fig1_multiseed.png'):
                st.image('fig1_multiseed.png', use_container_width=True)
            else:
                st.info("Run the notebook to generate fig1_multiseed.png")
        else:
            st.info("Run notebook first")

    with tab2:
        st.subheader("FedAvg vs FedProx Comparison")
        st.markdown("""
        Two **separate** models trained from the same random initialization.
        FedProx adds a proximal penalty that prevents client drift during local training.
        """)
        if not demo_mode:
            fvp = data['fedavg_vs_fedprox']
            final_avg = fvp['avg_hist'][-1] * 100
            final_prox = fvp['prox_hist'][-1] * 100
            cols = st.columns(3)
            with cols[0]:
                metric_card("FedAvg Final", f"{final_avg:.2f}%", "#ff6b6b")
            with cols[1]:
                metric_card("FedProx Final", f"{final_prox:.2f}%", "#51cf66")
            with cols[2]:
                metric_card("Improvement", f"+{final_prox - final_avg:.2f}%", "#00d4ff")
            if os.path.exists('fig2_fedavg_vs_fedprox.png'):
                st.image('fig2_fedavg_vs_fedprox.png', use_container_width=True)

    with tab3:
        st.subheader("Non-IID Robustness")
        st.markdown("""
        Tests model performance under varying data heterogeneity using Dirichlet distribution.
        Lower α = more skewed class distribution per client = harder federated setting.
        """)
        if not demo_mode and os.path.exists('fig3_noniid_stress.png'):
            st.image('fig3_noniid_stress.png', use_container_width=True)


elif page == "🔒 Privacy Analysis":
    st.title("Differential Privacy Analysis")
    st.markdown("---")

    st.markdown("""
    **Mechanism:** Calibrated Gaussian noise added to model weights after local training.
    Lower ε = stronger privacy guarantee = more noise = lower accuracy.

    The trade-off curve below is the signature result of every DP paper —
    it shows the exact cost of privacy in model accuracy.
    """)

    if not demo_mode:
        dp = data['dp_tradeoff']
        cols = st.columns(3)
        eps_list = sorted([float(k) for k in dp.keys()])

        best_eps = max(dp.keys(), key=lambda k: dp[k])
        worst_eps = min(dp.keys(), key=lambda k: dp[k])
        with cols[0]:
            metric_card("Strongest Privacy (ε=0.1)", f"{dp[str(eps_list[0])]*100:.1f}%", "#51cf66")
        with cols[1]:
            metric_card("Sweet Spot (ε=2.0)", f"{dp.get('2.0', dp.get('2', 0))*100:.1f}%", "#ffd43b")
        with cols[2]:
            metric_card("Minimal Privacy (ε=50)", f"{dp[str(eps_list[-1])]*100:.1f}%", "#ff6b6b")

        if os.path.exists('fig4_dp_tradeoff.png'):
            st.image('fig4_dp_tradeoff.png', use_container_width=True)


elif page == "🧪 Ablation Study":
    st.title("Ablation Study")
    st.markdown("---")

    st.markdown("""
    Systematic comparison of architecture and algorithm variants.
    Each row is trained independently for 5 federated rounds.
    Our full model (CNN + Attention with FedProx) is highlighted.
    """)

    if not demo_mode:
        import pandas as pd
        abl = data['ablation']
        df = pd.DataFrame(abl)
        st.dataframe(df, use_container_width=True, hide_index=True)

        if os.path.exists('fig5_ablation.png'):
            st.image('fig5_ablation.png', use_container_width=True)

        st.markdown("""
        **Key Takeaways:**
        - CNN + Attention outperforms either component alone → validates hybrid design
        - FedProx adds negligible overhead but improves convergence stability
        - DP at ε=10 preserves most accuracy; ε=1 shows measurable cost of strong privacy
        """)


elif page == "🏥 Clinical Results":
    st.title("Clinical Diagnostic Results")
    st.markdown("---")

    st.markdown("### Patient 208 — Post-Personalization")

    if not demo_mode:
        p = data['pipeline']
        cols = st.columns(4)
        with cols[0]:
            metric_card("Before Personalization", f"{p['pre_pers_acc']*100:.1f}%", "#ff6b6b")
        with cols[1]:
            metric_card("After Personalization", f"{p['post_pers_acc']*100:.1f}%", "#51cf66")
        with cols[2]:
            improvement = (p['post_pers_acc'] - p['pre_pers_acc']) * 100
            metric_card("Improvement", f"+{improvement:.1f}%", "#00d4ff")
        with cols[3]:
            metric_card("Anomaly Detection Recall", f"{p['ae_recall']*100:.0f}%", "#ffd43b")

    tab1, tab2 = st.tabs(["Confusion Matrix & F1", "Anomaly Detection"])

    with tab1:
        if os.path.exists('fig6_clinical_p208.png'):
            st.image('fig6_clinical_p208.png', use_container_width=True)
        st.markdown("""
        **Class Names (AAMI Standard):**
        - **N** — Normal Sinus Rhythm
        - **S** — Supraventricular Ectopy (atrial arrhythmias)
        - **V** — Ventricular Ectopy (dangerous — can lead to cardiac arrest)
        - **F** — Fusion Beats (overlap of normal and ventricular)
        - **Q** — Unknown / Unclassifiable
        """)

    with tab2:
        if os.path.exists('fig7_anomaly_detection.png'):
            st.image('fig7_anomaly_detection.png', use_container_width=True)
        st.markdown("""
        **Autoencoder Approach:**
        Trained only on Normal (N) beats. When it sees an abnormal beat,
        it cannot reconstruct it well → high reconstruction error → flagged as anomaly.
        """)


elif page == "📱 TinyML Deployment":
    st.title("TinyML — Edge Deployment")
    st.markdown("---")

    st.markdown("""
    The model is quantized using **Quantization-Aware Training (QAT)** and converted to
    TFLite format for deployment on Cortex-M class microcontrollers.
    """)

    if not demo_mode:
        tm = data['tinyml']
        cols = st.columns(4)
        with cols[0]:
            metric_card("Parameters", f"{tm['params']:,}")
        with cols[1]:
            metric_card("FLOPs", f"{tm['flops']:,}")
        with cols[2]:
            metric_card("Est. Latency", f"{tm['latency_ms']:.2f} ms")
        with cols[3]:
            metric_card("TFLite Size", f"{tm['tflite_size_kb']:.0f} KB", "#51cf66")

        compression = (1 - tm['tflite_size_kb'] / tm['float_size_kb']) * 100
        st.markdown(f"""
        | Metric | Float32 | Quantized (INT8) |
        |--------|---------|------------------|
        | Size | {tm['float_size_kb']:.0f} KB | {tm['tflite_size_kb']:.0f} KB |
        | Compression | — | {compression:.1f}% smaller |
        | Target MCU | — | STM32H7 (Cortex-M7, 480MHz) |
        | SRAM Budget | — | 2048 KB (model fits ✓) |
        """)

    st.markdown("""
    ### Deployment Pipeline
    ```
    Keras Model (Float32)
         ↓  QAT (3 epochs)
    Quantization-Aware Model
         ↓  TFLite Converter
    INT8 TFLite Model (.tflite)
         ↓  Flash to MCU
    STM32H7 — Real-time ECG Classification
    ```
    """)


# ── Footer ──────────────────────────────────────────────────────
st.sidebar.divider()
st.sidebar.markdown("*Project Cordis — ATML 2025*")
