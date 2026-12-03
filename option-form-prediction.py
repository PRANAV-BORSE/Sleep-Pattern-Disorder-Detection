import streamlit as st
import pandas as pd
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# --------------------------------------------------
# Streamlit Page Config
# --------------------------------------------------

st.set_page_config(
    page_title="Option Form Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Option Form Prediction")
st.write("Fill in your academic details to get a recommended college.")

# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "realistic_option_form_prediction_2000.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model.pkl"
)

# --------------------------------------------------
# Dataset Check
# --------------------------------------------------

if not os.path.exists(DATASET_PATH):
    st.error(f"Dataset not found:\n{DATASET_PATH}")
    st.stop()

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

try:
    df = pd.read_csv(DATASET_PATH)

except Exception as e:
    st.error(f"Error reading dataset: {e}")
    st.stop()

# Clean column names

df.columns = (
    df.columns
    .astype(str)
    .str.strip()
)

# --------------------------------------------------
# Required Columns
# --------------------------------------------------

required_columns = [
    "HSC_Percentage",
    "MHTCET_Percentile",
    "JEE_Percentile",
    "Preferred_Branch",
    "State",
    "Predicted_College"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error("Dataset is missing required columns.")

    st.write("Missing Columns:")
    st.write(missing_columns)

    st.write("Available Columns:")
    st.write(df.columns.tolist())

    st.stop()

# --------------------------------------------------
# Keep Required Columns
# --------------------------------------------------

df = df[required_columns].copy()

# --------------------------------------------------
# Clean Data
# --------------------------------------------------

numeric_cols = [
    "HSC_Percentage",
    "MHTCET_Percentile",
    "JEE_Percentile"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df.dropna(inplace=True)

# --------------------------------------------------
# Label Encoding
# --------------------------------------------------

le_branch = LabelEncoder()
le_state = LabelEncoder()

df["Preferred_Branch"] = le_branch.fit_transform(
    df["Preferred_Branch"].astype(str)
)

df["State"] = le_state.fit_transform(
    df["State"].astype(str)
)

# --------------------------------------------------
# Features & Target
# --------------------------------------------------

X = df[
    [
        "HSC_Percentage",
        "MHTCET_Percentile",
        "JEE_Percentile",
        "Preferred_Branch",
        "State"
    ]
]

y = df["Predicted_College"].astype(str)

# --------------------------------------------------
# Train/Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# --------------------------------------------------
# Train Model
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# --------------------------------------------------
# Save Model
# --------------------------------------------------

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

# --------------------------------------------------
# Accuracy
# --------------------------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

st.success("✅ Model Trained Successfully")

st.metric(
    "Accuracy",
    f"{accuracy * 100:.2f}%"
)

# --------------------------------------------------
# Prediction Form
# --------------------------------------------------

st.subheader("Enter Student Details")

with st.form("prediction_form"):

    hsc_percentage = st.number_input(
        "HSC Percentage",
        min_value=0.0,
        max_value=100.0,
        value=75.0
    )

    mhtcet_percentile = st.number_input(
        "MHT-CET Percentile",
        min_value=0.0,
        max_value=100.0,
        value=90.0
    )

    jee_percentile = st.number_input(
        "JEE Percentile",
        min_value=0.0,
        max_value=100.0,
        value=85.0
    )

    preferred_branch = st.selectbox(
        "Preferred Branch",
        le_branch.classes_
    )

    state = st.selectbox(
        "State",
        le_state.classes_
    )

    submit = st.form_submit_button(
        "Predict College"
    )

# --------------------------------------------------
# Predict
# --------------------------------------------------

if submit:

    branch_encoded = le_branch.transform(
        [preferred_branch]
    )[0]

    state_encoded = le_state.transform(
        [state]
    )[0]

    input_data = pd.DataFrame(
        {
            "HSC_Percentage": [hsc_percentage],
            "MHTCET_Percentile": [mhtcet_percentile],
            "JEE_Percentile": [jee_percentile],
            "Preferred_Branch": [branch_encoded],
            "State": [state_encoded]
        }
    )

    college = model.predict(
        input_data
    )[0]

    st.success(
        f"🎯 Recommended College: {college}"
    )

# --------------------------------------------------
# Dataset Information
# --------------------------------------------------

with st.expander("Dataset Information"):

    st.write("Shape:")
    st.write(df.shape)

    st.write("Columns:")
    st.write(df.columns.tolist())

    st.write("Preview:")
    st.dataframe(df.head())