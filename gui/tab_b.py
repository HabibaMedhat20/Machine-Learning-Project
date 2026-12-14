"""
Tab B: Image Classification (Part B - Fruits-360 Classification & Clustering)
"""
import pathlib
import io
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from PIL import Image
from skimage.feature import hog
from skimage.color import rgb2hsv

try:
    from gui.common import resolve_model_path, get_project_root
except ImportError:
    from common import resolve_model_path, get_project_root


FRUIT_ICONS = {
    "Apple Red 1": "🍎",
    "Cherry 1": "🍒",
    "Pomegranate 1": "🫐",
    "Strawberry 1": "🍓",
    "Tomato Cherry Red 1": "🍅",
}


@st.cache_resource
def load_part_b_models():
    """
    Loads Part B metadata, scaler, PCA, classifiers, and KMeans with joblib once.
    Returns (artifacts_dict, missing_files_list).
    """
    files_to_load = {
        "Metadata": resolve_model_path("part_b_meta.joblib", "Part B"),
        "Scaler": resolve_model_path("part_b_scaler.joblib", "Part B"),
        "PCA": resolve_model_path("part_b_pca.joblib", "Part B"),
        "Logistic Regression": resolve_model_path("part_b_logistic_regression.joblib", "Part B"),
        "KNN Classifier": resolve_model_path("part_b_knn.joblib", "Part B"),
        "K-Means": resolve_model_path("part_b_kmeans.joblib", "Part B"),
    }

    missing = [
        f"{name}: {path.name}"
        for name, path in files_to_load.items()
        if not path.is_file()
    ]
    if missing:
        return None, missing

    artifacts = {
        "meta": joblib.load(files_to_load["Metadata"]),
        "scaler": joblib.load(files_to_load["Scaler"]),
        "pca": joblib.load(files_to_load["PCA"]),
        "lr": joblib.load(files_to_load["Logistic Regression"]),
        "knn": joblib.load(files_to_load["KNN Classifier"]),
        "kmeans": joblib.load(files_to_load["K-Means"]),
    }
    return artifacts, []


def extract_features(img_arr: np.ndarray, hog_params: dict, hist_bins: int) -> np.ndarray:
    """
    Exact feature extraction pipeline used during Part B training:
    - Grayscale conversion for HOG (shape and texture)
    - HSV color histogram (color distribution)
    - Concatenation: 1,764 (HOG) + 48 (HSV color) = 1,812 features
    """
    # img_arr: float32 array (64, 64, 3) with values in [0, 1]
    gray = img_arr.mean(axis=2)
    hog_vec = hog(gray, **hog_params)

    hsv = rgb2hsv(img_arr)
    hist = np.concatenate([
        np.histogram(hsv[..., k], bins=hist_bins, range=(0, 1))[0]
        for k in range(3)
    ]).astype(np.float32)
    hist /= hist.sum()

    return np.concatenate([hog_vec, hist])


def get_sample_images() -> dict:
    """Finds one sample test image for each of the 5 fruit classes."""
    root = get_project_root()
    test_dir = root / "Part B" / "fruits_subset" / "Test"
    samples = {}
    if test_dir.is_dir():
        for class_dir in sorted(test_dir.iterdir()):
            if class_dir.is_dir():
                jpgs = list(class_dir.glob("*.jpg"))
                if jpgs:
                    samples[class_dir.name] = jpgs[0]
    return samples


def set_sample_image(class_name: str, path: pathlib.Path):
    """Callback to load a sample image path into session state."""
    st.session_state["part_b_sample_selected"] = class_name
    st.session_state["part_b_sample_path"] = str(path)


def render_tab_b():
    """
    Renders Tab 2: Image Classification (Part B - Fruits-360).
    """
    st.subheader("🍎 Fruit Recognition & Clustering")
    st.caption(
        "Classify fruit images into 5 visually similar red fruit classes using HOG + Color Features, PCA, and ML models."
    )

    artifacts, missing_files = load_part_b_models()
    if missing_files:
        st.error(
            "Cannot load Part B models. The following file(s) are missing:\n\n"
            + "\n".join(f"- `{f}`" for f in missing_files)
        )
        return

    meta = artifacts["meta"]
    classes = meta["classes"]
    img_size = meta.get("img_size", 64)

    # 1. Quick Sample Buttons
    samples = get_sample_images()
    if samples:
        st.markdown("**Quick Test Samples from Dataset (click to test immediately):**")
        sample_cols = st.columns(len(samples))
        for i, (c_name, p) in enumerate(samples.items()):
            icon = FRUIT_ICONS.get(c_name, "🍎")
            sample_cols[i].button(
                f"{icon} {c_name}",
                key=f"part_b_sample_{i}",
                on_click=set_sample_image,
                args=(c_name, p),
                use_container_width=True,
            )

    # 2. File Uploader
    st.markdown("---")
    uploaded_file = st.file_uploader(
        "Upload a fruit image (JPG, PNG, or WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="part_b_file_uploader",
        help="Upload an image of a single fruit. It will be resized to 64x64 RGB.",
    )

    # Determine which image to process
    pil_image = None
    source_label = ""

    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file)
            source_label = f"Uploaded File: `{uploaded_file.name}`"
        except Exception as e:
            st.error(f"Cannot open uploaded image file: {str(e)}")
            return
    elif "part_b_sample_path" in st.session_state and st.session_state["part_b_sample_path"]:
        sample_p = pathlib.Path(st.session_state["part_b_sample_path"])
        if sample_p.is_file():
            try:
                pil_image = Image.open(sample_p)
                source_label = f"Sample: `{st.session_state.get('part_b_sample_selected', sample_p.parent.name)}`"
            except Exception as e:
                st.error(f"Cannot open sample image: {str(e)}")
                return

    if pil_image is None:
        st.info("👆 Please upload an image or select one of the quick test samples above.")
        return

    # Display Image & Preprocessing Preview
    st.markdown(f"**Image Source:** {source_label}")
    img_col1, img_col2 = st.columns([1, 3])

    with img_col1:
        st.image(pil_image, caption=f"Original ({pil_image.width}x{pil_image.height})", width=180)

    with img_col2:
        st.markdown(
            f"""
            **Target Classes (5 Red & Round Fruits):**
            - 🍎 `Apple Red 1`
            - 🍒 `Cherry 1`
            - 🫐 `Pomegranate 1`
            - 🍓 `Strawberry 1`
            - 🍅 `Tomato Cherry Red 1`
            
            *Preprocessing Pipeline:* Resize $\\to$ $64\\times 64$ RGB $\\to$ Normalize $[0, 1]$ $\\to$ HOG (1,764) + HSV Color Hist (48) $\\to$ StandardScaler $\\to$ PCA (322 components, 95% variance).
            """
        )

    classify_btn = st.button("Classify & Cluster Fruit Image", type="primary", use_container_width=True)

    if classify_btn:
        try:
            # 1. Resize and normalize
            resized_img = pil_image.convert("RGB").resize((img_size, img_size))
            img_arr = np.asarray(resized_img, dtype=np.float32) / 255.0

            # 2. Extract features
            f_raw = extract_features(img_arr, meta["hog_params"], meta["hist_bins"])[None, :]

            # 3. Scale and apply PCA
            f_scaled = artifacts["scaler"].transform(f_raw)
            z = artifacts["pca"].transform(f_scaled)

            # 4. Supervised Model 1: Logistic Regression
            lr_pred_idx = int(artifacts["lr"].predict(z)[0])
            lr_proba = artifacts["lr"].predict_proba(z)[0]
            lr_pred_class = classes[lr_pred_idx]
            lr_confidence = float(lr_proba[lr_pred_idx] * 100)

            # 5. Supervised Model 2: KNN Classifier (k=1)
            knn_pred_idx = int(artifacts["knn"].predict(z)[0])
            knn_pred_class = classes[knn_pred_idx]

            # 6. Unsupervised Clustering: K-Means
            km_cluster = int(artifacts["kmeans"].predict(z)[0])
            km_mapped_idx = meta["cluster_to_class"].get(km_cluster, 0)
            km_mapped_class = classes[km_mapped_idx]

            st.write("---")
            st.markdown("### 🏆 Prediction & Clustering Results")

            card_col1, card_col2, card_col3 = st.columns(3)

            with card_col1:
                icon_lr = FRUIT_ICONS.get(lr_pred_class, "🍎")
                st.markdown("#### 🔹 Logistic Regression")
                st.success(f"{icon_lr} **{lr_pred_class}**")
                st.metric("Confidence", f"{lr_confidence:.1f}%")
                st.caption("Supervised linear classifier with multi-class softmax probabilities.")

            with card_col2:
                icon_knn = FRUIT_ICONS.get(knn_pred_class, "🍎")
                st.markdown("#### 🔹 KNN Classifier (k=1)")
                st.success(f"{icon_knn} **{knn_pred_class}**")
                st.metric("Neighbor Match", "Exact (1-NN)")
                st.caption("Supervised non-parametric classifier using nearest neighbor in 322-D PCA space.")

            with card_col3:
                icon_km = FRUIT_ICONS.get(km_mapped_class, "🍎")
                st.markdown("#### 🔸 K-Means (Unsupervised)")
                st.info(f"🏷️ **Cluster #{km_cluster}** $\\to$ {icon_km} {km_mapped_class}")
                st.metric("Cluster ID", f"Group {km_cluster}")
                st.caption("Unsupervised clustering (never saw true labels). Mapped to majority training label.")

            # Agreement banner
            if lr_pred_class == knn_pred_class:
                st.success(
                    f"🎯 **Supervised Consensus:** Both Logistic Regression and KNN agreed on **{lr_pred_class}**!"
                )
            else:
                st.warning(
                    f"⚠️ **Supervised Disagreement:** Logistic Regression predicted **{lr_pred_class}** while KNN predicted **{knn_pred_class}**."
                )

            # Probability Breakdown Chart
            st.markdown("#### 📈 Logistic Regression Class Probabilities:")
            prob_df = pd.DataFrame({
                "Fruit Class": [f"{FRUIT_ICONS.get(c, '')} {c}" for c in classes],
                "Probability (%)": (lr_proba * 100).round(2),
            })
            st.bar_chart(prob_df.set_index("Fruit Class"), color="#e74c3c")

            # Technical Inspection Expander
            with st.expander("🔍 Technical Feature & PCA Representation"):
                st.markdown(
                    f"""
                    - **Raw Input Image:** {pil_image.width}$\\times${pil_image.height} pixels
                    - **Standardized Size:** {img_size}$\\times${img_size} RGB
                    - **HOG Shape Features:** 1,764 features (9 orientations, $8\\times 8$ cells, $2\\times 2$ blocks)
                    - **HSV Color Histogram:** 48 features (16 bins $\\times$ 3 channels)
                    - **Total Extracted Features:** 1,812 numerical values
                    - **PCA Reduced Dimension:** 322 components (preserves 95% cumulative variance)
                    - **K-Means Cluster Centroid Distance:** Nearest cluster index #{km_cluster}
                    """
                )
                z_preview = pd.Series(z[0][:10], index=[f"PC_{i+1}" for i in range(10)], name="Top 10 Principal Components")
                st.dataframe(z_preview.to_frame(), use_container_width=True)

        except Exception as e:
            st.error(f"Image classification failed: {str(e)}")
