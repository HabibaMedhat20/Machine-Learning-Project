"""
Tab A: Medical Insurance Cost Prediction (Part A - Numerical Regression)
"""
import pathlib
import pandas as pd
import streamlit as st
import joblib

try:
    from gui.common import resolve_model_path
except ImportError:
    from common import resolve_model_path


PART_A_EXAMPLES = {
    "Young Non-Smoker (Low Risk)": {
        "age": 20,
        "sex": "female",
        "bmi": 21.5,
        "children": 0,
        "smoker": "no",
        "region": "northwest",
    },
    "Average Parent (Moderate Risk)": {
        "age": 40,
        "sex": "male",
        "bmi": 28.5,
        "children": 2,
        "smoker": "no",
        "region": "northeast",
    },
    "Older Smoker (High Risk)": {
        "age": 55,
        "sex": "male",
        "bmi": 34.0,
        "children": 1,
        "smoker": "yes",
        "region": "southeast",
    },
}


@st.cache_resource
def load_part_a_models():
    """
    Loads Part A preprocessor and regression models with joblib once.
    Returns (artifacts_dict, missing_files_list).
    """
    files_to_load = {
        "Preprocessor": resolve_model_path("part_a_preprocessor.joblib", "Part A"),
        "Linear Regression": resolve_model_path("part_a_linear_regression.joblib", "Part A"),
        "KNN Regressor": resolve_model_path("part_a_knn.joblib", "Part A"),
    }

    missing = [
        f"{name}: {path.name}"
        for name, path in files_to_load.items()
        if not path.is_file()
    ]
    if missing:
        return None, missing

    artifacts = {
        "preprocessor": joblib.load(files_to_load["Preprocessor"]),
        "lr": joblib.load(files_to_load["Linear Regression"]),
        "knn": joblib.load(files_to_load["KNN Regressor"]),
    }
    return artifacts, []


def set_example_a(example_data: dict):
    """Sets session state keys for Part A input widgets."""
    for key, value in example_data.items():
        st.session_state[f"part_a_{key}"] = value


def render_tab_a():
    """
    Renders Tab 1: Medical Insurance Cost Prediction (Part A).
    """
    st.subheader("🏥 Medical Insurance Cost Prediction")
    st.caption(
        "Predict estimated annual medical insurance charges ($) based on personal and demographic health factors."
    )

    artifacts, missing_files = load_part_a_models()
    if missing_files:
        st.error(
            "Cannot load Part A models. The following file(s) are missing:\n\n"
            + "\n".join(f"- `{f}`" for f in missing_files)
        )
        return

    # Quick Presets
    st.markdown("**Quick Preset Profiles (click to populate):**")
    preset_cols = st.columns(len(PART_A_EXAMPLES))
    for i, (name, data) in enumerate(PART_A_EXAMPLES.items()):
        preset_cols[i].button(
            name,
            key=f"part_a_preset_{i}",
            on_click=set_example_a,
            args=(data,),
            use_container_width=True,
        )

    # Initialize session state defaults if absent
    if "part_a_age" not in st.session_state:
        st.session_state["part_a_age"] = 40
    if "part_a_sex" not in st.session_state:
        st.session_state["part_a_sex"] = "male"
    if "part_a_bmi" not in st.session_state:
        st.session_state["part_a_bmi"] = 30.0
    if "part_a_children" not in st.session_state:
        st.session_state["part_a_children"] = 2
    if "part_a_smoker" not in st.session_state:
        st.session_state["part_a_smoker"] = "no"
    if "part_a_region" not in st.session_state:
        st.session_state["part_a_region"] = "northeast"

    # Input Form / Columns
    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=64,
            key="part_a_age",
            step=1,
            help="Age of primary beneficiary (dataset range: 18 to 64)",
        )
        sex = st.selectbox(
            "Sex",
            options=["male", "female"],
            key="part_a_sex",
            help="Biological sex of the insurance contractor",
        )
        bmi = st.number_input(
            "BMI (Body Mass Index)",
            min_value=15.0,
            max_value=55.0,
            key="part_a_bmi",
            step=0.1,
            format="%.1f",
            help="Body Mass Index in kg/m² (normal range: 18.5 - 24.9)",
        )

    with col2:
        children = st.number_input(
            "Children / Dependents",
            min_value=0,
            max_value=5,
            key="part_a_children",
            step=1,
            help="Number of dependents covered by insurance (0 to 5)",
        )
        smoker = st.selectbox(
            "Smoker Status",
            options=["no", "yes"],
            key="part_a_smoker",
            help="Whether the beneficiary smokes tobacco (strongest driver of charges)",
        )
        region = st.selectbox(
            "US Residential Region",
            options=["northeast", "northwest", "southeast", "southwest"],
            key="part_a_region",
            help="Beneficiary's residential area in the United States",
        )

    st.write("")
    predict_clicked = st.button("Calculate Insurance Charges", type="primary", use_container_width=True)

    if predict_clicked:
        # Validate inputs
        if age < 18 or age > 64:
            st.warning("Age must be between 18 and 64.")
            return
        if bmi < 15.0 or bmi > 55.0:
            st.warning("BMI must be between 15.0 and 55.0.")
            return

        # Prepare exact dataframe expected by preprocessor
        input_df = pd.DataFrame([{
            "age": int(age),
            "sex": str(sex),
            "bmi": float(bmi),
            "children": int(children),
            "smoker": str(smoker),
            "region": str(region),
        }])

        try:
            # Transform input features with pre-fitted ColumnTransformer
            x_transformed = artifacts["preprocessor"].transform(input_df)

            # Generate predictions
            pred_lr = float(artifacts["lr"].predict(x_transformed)[0])
            pred_knn = float(artifacts["knn"].predict(x_transformed)[0])

            # Charges cannot be negative in the real world
            pred_lr_clipped = max(pred_lr, 0.0)
            pred_knn_clipped = max(pred_knn, 0.0)

            st.write("---")
            st.markdown("### 📊 Prediction Results")

            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.markdown("#### Linear Regression")
                st.metric(
                    label="Estimated Charges",
                    value=f"${pred_lr_clipped:,.2f}",
                )
                st.caption("Parametric global model: fits a weighted linear hyper-plane over all 9 transformed features.")

            with res_col2:
                st.markdown("#### KNN Regressor (k=3)")
                st.metric(
                    label="Estimated Charges",
                    value=f"${pred_knn_clipped:,.2f}",
                )
                st.caption("Non-parametric local model: finds the 3 nearest neighbors in scaled feature space and averages their charges.")

            # Model Comparison & Delta
            diff = abs(pred_lr_clipped - pred_knn_clipped)
            avg_pred = (pred_lr_clipped + pred_knn_clipped) / 2.0
            pct_diff = (diff / avg_pred * 100) if avg_pred > 0 else 0

            st.info(
                f"**Model Agreement:** The predictions differ by **${diff:,.2f}** ({pct_diff:.1f}% relative difference). "
                f"{'The smoker penalty dominates both predictions.' if smoker == 'yes' else 'Both models reflect low baseline healthcare risk.'}"
            )

            # Feature inspect expander
            with st.expander("🔍 Preprocessing Inspection (9 Transformed Features)"):
                st.markdown("**Original Input:**")
                st.dataframe(input_df, hide_index=True)
                
                num_features = ["age (scaled)", "bmi (scaled)", "children (scaled)"]
                cat_features = ["sex_male", "smoker_yes", "region_northwest", "region_southeast", "region_southwest"]
                feature_labels = num_features + cat_features
                
                transformed_series = pd.Series(x_transformed[0], index=feature_labels, name="Feature Value")
                st.markdown("**Scaled & One-Hot Encoded Vector:**")
                st.dataframe(transformed_series.to_frame(), use_container_width=True)

        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
