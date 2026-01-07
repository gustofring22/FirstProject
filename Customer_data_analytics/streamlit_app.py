import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Customer Segmentation Predictor",
    page_icon="CS",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_raw_data() -> pd.DataFrame:
    """Load the customer dataset and drop unused identifiers."""
    df = pd.read_csv("Customers.csv")
    df = df.drop(columns=["CustomerID"], errors="ignore")
    return df


def make_income_bucketizer(series: pd.Series):
    """Return a function and cut points that bin income like the training data."""
    cuts = series.quantile([0.25, 0.5, 0.75]).to_dict()

    def bucket(val: float) -> str:
        if val <= cuts[0.25]:
            return "Low"
        if val <= cuts[0.5]:
            return "Medium"
        if val <= cuts[0.75]:
            return "High"
        return "Very High"

    return bucket, cuts


def bucket_with_cuts(val: float, cuts: dict) -> str:
    """Bucket a value using existing cut points."""
    if val <= cuts[0.25]:
        return "Low"
    if val <= cuts[0.5]:
        return "Medium"
    if val <= cuts[0.75]:
        return "High"
    return "Very High"


@st.cache_resource(show_spinner=False)
def train_model():
    """Train the preprocessing pipeline and KMeans model from the CSV."""
    df = load_raw_data().copy()
    df["Experience Category"] = np.where(df["Work Experience"] <= 5, "Junior", "Senior")
    income_bucket, cuts = make_income_bucketizer(df["Annual Income ($)"])
    df["Income Bracket"] = df["Annual Income ($)"].apply(income_bucket)

    numeric_cols = [
        "Age",
        "Annual Income ($)",
        "Spending Score (1-100)",
        "Work Experience",
        "Family Size",
    ]
    cat_cols = ["Gender", "Profession", "Experience Category", "Income Bracket"]
    feature_cols = numeric_cols + cat_cols

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model = KMeans(n_clusters=4, random_state=42, n_init=20)
    pipeline = Pipeline([
        ("prep", preprocessor),
        ("kmeans", model),
    ])
    pipeline.fit(df[feature_cols])

    cluster_names = {
        0: "High Earners - Experienced",
        1: "Budget-Conscious Juniors",
        2: "Frugal Seniors",
        3: "Affluent Young Professionals",
    }

    return pipeline, cuts, cluster_names, feature_cols, numeric_cols, cat_cols


def predict_cluster(pipeline, cuts, cluster_names, feature_cols, payload: dict):
    """Predict cluster and return id + readable name."""
    df = pd.DataFrame([payload])
    df["Experience Category"] = np.where(df["Work Experience"] <= 5, "Junior", "Senior")
    df["Income Bracket"] = df["Annual Income ($)"].apply(lambda v: bucket_with_cuts(v, cuts))
    pred = int(pipeline.predict(df[feature_cols])[0])
    label = cluster_names.get(pred, f"Cluster {pred}")
    return pred, label, df


# --- App layout ---
st.title("Customer Segmentation Analysis")
st.write(
    "Interactive app that mirrors the notebook pipeline: it fits a KMeans model on the "
    "raw dataset and lets you score new customers to see their segment."
)

raw_df = load_raw_data()
pipeline, income_cuts, cluster_names, feature_cols, numeric_cols, cat_cols = train_model()

with st.expander("Cluster names"):
    for cid, name in cluster_names.items():
        st.write(f"{cid}: {name}")

st.sidebar.header("Reference data (sample)")
st.sidebar.dataframe(raw_df.head(10))

# Input form
st.subheader("Enter customer details")
with st.form("predict_form"):
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    income = st.number_input("Annual Income ($)", min_value=0, max_value=200000, value=60000, step=500)
    spending = st.slider("Spending Score (1-100)", min_value=1, max_value=100, value=50)
    work_exp = st.number_input("Work Experience (years)", min_value=0, max_value=40, value=5)
    family_size = st.number_input("Family Size", min_value=1, max_value=10, value=3)

    gender_options = sorted(raw_df["Gender"].dropna().unique().tolist()) or ["Male", "Female"]
    profession_options = sorted(raw_df["Profession"].dropna().unique().tolist()) or ["Engineer", "Doctor", "Lawyer"]

    gender = st.selectbox("Gender", options=gender_options)
    profession = st.selectbox("Profession", options=profession_options)

    submitted = st.form_submit_button("Predict segment")

if submitted:
    payload = {
        "Age": age,
        "Annual Income ($)": income,
        "Spending Score (1-100)": spending,
        "Work Experience": work_exp,
        "Family Size": family_size,
        "Gender": gender,
        "Profession": profession,
    }
    cluster_id, cluster_label, transformed_df = predict_cluster(
        pipeline, income_cuts, cluster_names, feature_cols, payload
    )

    st.success(f"Predicted cluster: {cluster_label} (id {cluster_id})")
    st.caption("Features used for this prediction (after feature engineering):")
    st.dataframe(transformed_df)

st.divider()
st.write(
    "Run locally: `streamlit run streamlit_app.py` from the repository root. "
    "The model is trained on Customers.csv each time the app starts; cache is used "
    "to keep it fast during a session."
)
