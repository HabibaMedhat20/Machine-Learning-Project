"""
Tab C: SMS Spam Detection (Part C - Text Classification)
Updated to use the official UCI SMS Spam Collection dataset and retrained models.
"""
import html
import pathlib
import re
import pandas as pd
import streamlit as st
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:
    from gui.common import resolve_model_path
except ImportError:
    from common import resolve_model_path


# Example messages specified in requirements
EXAMPLES = [
    "WINNER!! You have won a 1000 pound prize. Call 09061701461 now to claim your reward",
    "Free entry in a weekly competition! Text WIN to 80086 now",
    "Hey, are we still meeting for lunch tomorrow?",
    "Ok I will call you when I get home",
]


def clean_text(text: str) -> str:
    """
    Exact preprocessing function used during training:
    - HTML unescape and lowercase
    - Remove HTML tags
    - Keep only lowercase letters and spaces
    - Remove English stopwords
    """
    text = html.unescape(text.lower())
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]
    return " ".join(words)


@st.cache_resource
def load_part_c_models():
    """
    Loads saved models with joblib once.
    Returns (artifacts_dict, missing_files_list).
    """
    files_to_load = {
        "TF-IDF Vectorizer": resolve_model_path("part_c_tfidf.joblib", "Part C"),
        "Logistic Regression": resolve_model_path("part_c_logistic_regression.joblib", "Part C"),
        "Linear SVM": resolve_model_path("part_c_linear_svm.joblib", "Part C"),
    }

    missing = [
        f"{name}: {path.name}"
        for name, path in files_to_load.items()
        if not path.is_file()
    ]
    if missing:
        return None, missing

    artifacts = {
        "tfidf": joblib.load(files_to_load["TF-IDF Vectorizer"]),
        "lr": joblib.load(files_to_load["Logistic Regression"]),
        "svm": joblib.load(files_to_load["Linear SVM"]),
    }
    return artifacts, []


def set_example_sms(example_text: str):
    """Callback to populate the text area via session_state."""
    st.session_state["part_c_sms_input"] = example_text


def render_tab_c():
    """
    Renders Tab 3: Text Classification (SMS Spam Detection).
    """
    st.subheader("💬 SMS Spam Detection")
    st.caption("Classify SMS text messages as SPAM or HAM using TF-IDF features and trained linear models.")

    # 1. Load models
    artifacts, missing = load_part_c_models()
    if missing:
        st.error(
            "Cannot load Part C models. The following file(s) are missing:\n\n"
            + "\n".join(f"- `{m}`" for m in missing)
        )
        return

    # 2. Initialize session_state for input
    if "part_c_sms_input" not in st.session_state:
        st.session_state["part_c_sms_input"] = ""

    # 3. Example buttons
    st.markdown("**Quick Example Messages (click to test):**")
    ex_cols = st.columns(4)
    labels = ["🎁 Winner Prize (Spam)", "🎟️ Free Entry (Spam)", "🥗 Lunch Meet (Ham)", "🏠 Call Home (Ham)"]
    for i, (label, ex_text) in enumerate(zip(labels, EXAMPLES)):
        ex_cols[i].button(
            label,
            key=f"part_c_ex_{i}",
            on_click=set_example_sms,
            args=(ex_text,),
            use_container_width=True,
        )

    # 4. Text Area Input
    st.markdown("---")
    message = st.text_area(
        "SMS Message Text",
        key="part_c_sms_input",
        height=110,
        placeholder="Type or paste your SMS message here...",
        help="Enter the raw text of the SMS message to classify.",
    )

    # 5. Classify Button
    classify_clicked = st.button("Classify SMS Message", type="primary", use_container_width=True)

    if classify_clicked:
        # Edge case: Empty or whitespace-only input
        if not message or not message.strip():
            st.warning("Please type or select a message first.")
            return

        # Preprocessing
        cleaned = clean_text(message)

        # Edge case: Cleaned text is empty (e.g. only numbers, punctuation, or emoticons)
        if not cleaned:
            st.info(
                "ℹ️ No words were left after cleaning (for example only numbers or emoticons). "
                "The models will predict on an empty feature vector, so the result is based on the model intercept."
            )

        # Vectorization using fitted TF-IDF (transform ONLY)
        X = artifacts["tfidf"].transform([cleaned])

        # Model Predictions
        lr_pred = int(artifacts["lr"].predict(X)[0])
        lr_proba = float(artifacts["lr"].predict_proba(X)[0][1])  # Class 1 = spam
        svm_pred = int(artifacts["svm"].predict(X)[0])
        svm_score = float(artifacts["svm"].decision_function(X)[0])

        st.write("---")
        st.markdown("### 📊 Classification Results")

        # Display results side by side
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 🔹 Logistic Regression (C=100)")
            if lr_pred == 1:
                st.error("🚨 **SPAM**")
            else:
                st.success("✅ **HAM (Legitimate)**")

            st.metric("Spam Probability", f"{lr_proba * 100:.1f}%")
            st.progress(lr_proba, text=f"Spam Probability: {lr_proba * 100:.1f}%")
            st.caption("Softmax probability derived from logistic sigmoid function.")

        with col2:
            st.markdown("#### 🔹 Linear SVM (C=1)")
            if svm_pred == 1:
                st.error("🚨 **SPAM**")
            else:
                st.success("✅ **HAM (Legitimate)**")

            st.metric("Decision Score", f"{svm_score:.3f}")
            st.caption("Signed distance to separating hyperplane: > 0 indicates spam, < 0 indicates ham.")

        # Disagreement warning
        if lr_pred != svm_pred:
            st.warning("⚠️ The two models disagree on this message! Logistic Regression and Linear SVM produced different classifications.")
        else:
            st.success("🎯 **Model Consensus:** Both Logistic Regression and Linear SVM reached the exact same classification decision.")

        # Expander: What the model saw
        with st.expander("🔍 Feature Breakdown & Word Vocabulary Matching"):
            st.markdown(f"**Cleaned text:** `{cleaned}`" if cleaned else "**Cleaned text:** *(empty)*")

            feature_names = artifacts["tfidf"].get_feature_names_out()
            coefs = artifacts["lr"].coef_[0]
            nonzero_indices = X.nonzero()[1]

            if len(nonzero_indices) > 0:
                words_data = []
                for idx in nonzero_indices:
                    word = feature_names[idx]
                    tfidf_val = float(X[0, idx])
                    coef = float(coefs[idx])
                    contrib = tfidf_val * coef
                    words_data.append({
                        "Word": word,
                        "TF-IDF": round(tfidf_val, 4),
                        "Coefficient": round(coef, 4),
                        "Contribution": round(contrib, 4),
                        "Effect": "Pushes to SPAM (+)" if contrib > 0 else "Pushes to HAM (-)",
                    })
                df_contrib = pd.DataFrame(words_data).sort_values(by="Contribution", ascending=False)
                st.markdown("**Matched Vocabulary Words (sorted by spam contribution):**")
                st.dataframe(df_contrib, use_container_width=True, hide_index=True)
            else:
                st.write("No words from the message matched the TF-IDF vocabulary (3,000 words).")
