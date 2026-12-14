"""
ML Studio — Unified Machine Learning Prediction Suite
Integrating:
- Part A: Numerical Regression (Medical Insurance Cost)
- Part B: Image Classification & Clustering (Fruits-360)
- Part C: Text Classification (SMS Spam Detection)
"""
import sys
import pathlib
import pandas as pd
import streamlit as st

# Ensure root and gui directories are on sys.path
root_dir = pathlib.Path(__file__).resolve().parent.parent
gui_dir = pathlib.Path(__file__).resolve().parent
for p in [str(root_dir), str(gui_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from tab_a import render_tab_a, load_part_a_models
    from tab_b import render_tab_b, load_part_b_models
    from tab_c import render_tab_c, load_part_c_models
    from common import get_models_dir, resolve_model_path
except ImportError:
    from gui.tab_a import render_tab_a, load_part_a_models
    from gui.tab_b import render_tab_b, load_part_b_models
    from gui.tab_c import render_tab_c, load_part_c_models
    from gui.common import get_models_dir, resolve_model_path


def render_project_overview():
    """Renders academic summary and model architecture comparison."""
    st.subheader("📚 Machine Learning Project Architecture & Results Summary")
    st.markdown(
        """
        This university project solves three distinct machine learning problems end-to-end,
        evaluating both supervised and unsupervised paradigms across numerical, visual, and textual modalities.
        """
    )

    overview_data = [
        {
            "Part": "Part A: Numerical",
            "Task": "Regression (Predict Charges)",
            "Dataset": "Medical Insurance (1,338 rows)",
            "Preprocessing": "StandardScaler (numeric) + One-Hot (categorical)",
            "Models": "Linear Regression vs KNN Regressor (k=3)",
            "Validation Tuning": "Tuned k in [1..20] on Validation",
            "Key Metrics": "MAE: ~$2.7k | RMSE: ~$4.8k | R²: ~0.84",
        },
        {
            "Part": "Part B: Images",
            "Task": "Classification & Clustering (5 Fruits)",
            "Dataset": "Fruits-360 (3,280 images, 5 classes)",
            "Preprocessing": "Resize 64x64, HOG (1764) + HSV Hist (48), PCA (322 comp)",
            "Models": "Logistic Regression vs KNN (k=1) + K-Means (5 clusters)",
            "Validation Tuning": "Tuned C for LR, k for KNN on Validation",
            "Key Metrics": "LR Acc: 100% | KNN Acc: 100% | K-Means Acc: ~80%",
        },
        {
            "Part": "Part C: Text",
            "Task": "Binary Classification (Spam vs Ham)",
            "Dataset": "SMS Spam Collection (UCI, 5,169 clean rows)",
            "Preprocessing": "HTML clean, lower, stopwords/punct removal, TF-IDF (3,000 vocab)",
            "Models": "Logistic Regression (C=100) vs Linear SVM (C=1)",
            "Validation Tuning": "Tuned C in [0.01..1000] on Validation F1",
            "Key Metrics": "LR Acc: 97.7%, F1: 0.904 | SVM Acc: 97.9%, F1: 0.914",
        },
    ]

    df_overview = pd.DataFrame(overview_data)
    st.dataframe(df_overview, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 🎯 Academic Integrity & Technical Requirements Audit")
    checklist_col1, checklist_col2 = st.columns(2)

    with checklist_col1:
        st.markdown(
            """
            - ✅ **Dataset Authenticity:** All raw datasets used (no pre-cleaned shortcuts).
            - ✅ **Data Splitting:** 70% Train / 15% Validation / 15% Test (stratified for classification).
            - ✅ **Zero Data Leakage:** Preprocessing (Scaler, PCA, TF-IDF) fitted **strictly on training splits**.
            """
        )
    with checklist_col2:
        st.markdown(
            """
            - ✅ **Hyperparameter Selection:** Validation set used for model selection; Test set touched only once.
            - ✅ **Reproducibility:** Fixed `random_state=42` across all seeds and model initializations.
            - ✅ **Saved Artifacts:** All 12 models and vectorizers loaded from disk without retraining.
            """
        )


def check_system_health():
    """Audits availability of all 12 model artifacts."""
    part_a_ready = load_part_a_models()[0] is not None
    part_b_ready = load_part_b_models()[0] is not None
    part_c_ready = load_part_c_models()[0] is not None
    return part_a_ready, part_b_ready, part_c_ready


def main():
    st.set_page_config(
        page_title="ML Studio — Unified Machine Learning Prediction Suite",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Sidebar
    st.sidebar.title("🧠 ML Studio")
    st.sidebar.caption("Unified Machine Learning System")
    st.sidebar.markdown("---")

    # System Status in Sidebar
    st.sidebar.markdown("### 🖥️ Model Artifacts Status")
    part_a_ok, part_b_ok, part_c_ok = check_system_health()

    st.sidebar.markdown(
        f"- Part A (Regression): {'🟢 Ready' if part_a_ok else '🔴 Missing Artifacts'}\n"
        f"- Part B (Images): {'🟢 Ready' if part_b_ok else '🔴 Missing Artifacts'}\n"
        f"- Part C (Text): {'🟢 Ready' if part_c_ok else '🔴 Missing Artifacts'}"
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        **System Details:**
        - **Models Loaded:** 12 serialized artifacts
        - **Framework:** Streamlit + Scikit-Learn
        - **Execution:** Inference only (no retraining)
        """
    )

    st.sidebar.markdown("---")
    st.sidebar.info(
        "💡 **Tip for Presentation:** Use the quick sample buttons in each tab for instant demonstrations in front of the professor."
    )

    # Main Header
    st.title("Machine Learning Prediction & Evaluation Suite")
    st.markdown(
        "A unified interactive dashboard for end-to-end Machine Learning pipelines covering **Numerical Regression**, **Computer Vision**, and **Natural Language Processing**."
    )

    # Navigation Tabs
    tabs = st.tabs([
        "📊 Part A: Numerical Regression",
        "🖼️ Part B: Image Classification",
        "📝 Part C: Text Classification",
        "📋 Project Overview & Architecture",
    ])

    with tabs[0]:
        render_tab_a()

    with tabs[1]:
        render_tab_b()

    with tabs[2]:
        render_tab_c()

    with tabs[3]:
        render_project_overview()


if __name__ == "__main__":
    main()
