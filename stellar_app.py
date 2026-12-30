import streamlit as st
import joblib
import pandas as pd

# ---------------------------------------------------------
# Stellar Classification using Machine Learning
# Streamlit application
# ---------------------------------------------------------

st.set_page_config(
    page_title="Stellar Classification",
    page_icon="🔭",
    layout="centered"
)

st.title("🔭 Stellar Classification Project")
st.subheader("Classify astronomical objects using machine learning")
st.write(
    "Enter the astronomical measurements below to predict whether "
    "the object is a Galaxy, Star, or Quasar (QSO)."
)

# The notebook saves the trained XGBoost estimator under this name.
MODEL_PATH = "XGBoostmodel.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        f"Model file '{MODEL_PATH}' was not found. "
        "Place it in the same directory as app.py."
    )
    st.stop()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

st.header("Astronomical measurements")

with st.form("stellar_prediction_form"):
    st.caption("Enter the eight original features used by the notebook.")

    col1, col2 = st.columns(2)

    with col1:
        alpha = st.number_input(
            "Alpha (right ascension)", value=0.0, format="%.6f",
            help="Right ascension coordinate."
        )
        u = st.number_input("u magnitude", value=0.0, format="%.6f")
        r = st.number_input("r magnitude", value=0.0, format="%.6f")
        z = st.number_input("z magnitude", value=0.0, format="%.6f")

    with col2:
        delta = st.number_input(
            "Delta (declination)", value=0.0, format="%.6f",
            help="Declination coordinate."
        )
        g = st.number_input("g magnitude", value=0.0, format="%.6f")
        i = st.number_input("i magnitude", value=0.0, format="%.6f")
        redshift = st.number_input(
            "Redshift", value=0.0, format="%.6f"
        )

    submitted = st.form_submit_button(
        "🔍 Classify Astronomical Object",
        use_container_width=True
    )

if submitted:
    # Engineered features follow the formulas in the notebook.
    u_g = u - g
    g_r = g - r
    r_i = r - i
    i_z = i - z

    # Keep the exact feature order used to create X in the notebook.
    feature_order = [
        "alpha", "delta", "u", "g", "r", "i", "z", "redshift",
        "u_g", "g_r", "r_i", "i_z"
    ]

    input_data = pd.DataFrame(
        [[
            alpha, delta, u, g, r, i, z, redshift,
            u_g, g_r, r_i, i_z
        ]],
        columns=feature_order
    )

    try:
        prediction = int(model.predict(input_data)[0])

        # LabelEncoder in the notebook sorts class labels alphabetically.
        # For the standard dataset labels: GALAXY=0, QSO=1, STAR=2.
        class_names = {
            0: "Galaxy",
            1: "Quasar (QSO)",
            2: "Star"
        }

        predicted_class = class_names.get(
            prediction, f"Unknown class ({prediction})"
        )

        st.success("Classification completed!")
        st.subheader(f"Predicted object: {predicted_class}")

        with st.expander("View calculated colour features"):
            st.dataframe(
                pd.DataFrame({
                    "Feature": ["u_g", "g_r", "r_i", "i_z"],
                    "Calculated value": [u_g, g_r, r_i, i_z]
                }),
                hide_index=True,
                use_container_width=True
            )

    except Exception as exc:
        st.error(
            "Prediction failed. Check that the saved model was trained "
            "with the same 12 features and feature order as this app."
        )
        st.exception(exc)

st.divider()
st.caption(
    "Stellar Classification | Galaxy • Star • Quasar (QSO) "
    "| Powered by the trained XGBoost model"
)
