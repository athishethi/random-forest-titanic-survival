# app.py
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
from pathlib import Path

st.set_page_config(page_title="Titanic ML Trainer", layout="wide")

st.title("🚢 Titanic ML Model Trainer (Naive Bayes / Random Forest)")
st.write("Upload CSV → Train Model → Save joblib → Predict")

MODEL_PATH = "model.joblib"

# -----------------------------------------
# Load Dataset Section
# -----------------------------------------
st.header("1️⃣ Upload Titanic Dataset")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(r"C:\Users\athis\Desktop\random forest\titanic (3).csv")
    st.success("Dataset Loaded Successfully!")
    st.dataframe(df.head())
else:
    st.warning("⬆️ Upload your Titanic CSV file to continue.")
    st.stop()

# -----------------------------------------
# Data Preprocessing
# -----------------------------------------
st.header("2️⃣ Data Preprocessing")

# Drop rows with missing target (Survived)
if "Survived" not in df.columns:
    st.error("Dataset MUST contain a 'Survived' column!")
    st.stop()

df = df.dropna(subset=["Survived"])

# Fill missing numerical values
num_cols = df.select_dtypes(include=['int64','float64']).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Encode categorical columns
cat_cols = df.select_dtypes(include=['object']).columns
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

st.success("Preprocessing Complete!")

# -----------------------------------------
# Train-Test Split
# -----------------------------------------
st.header("3️⃣ Train-Test Split")

X = df.drop("Survived", axis=1)
y = df["Survived"]

test_size = st.slider("Select Test Size", 0.1, 0.5, 0.2)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

# -----------------------------------------
# Model Selection
# -----------------------------------------
st.header("4️⃣ Choose Model")

model_choice = st.selectbox("Select Model", ["Naive Bayes", "Random Forest"])

if st.button("Train Model"):
    if model_choice == "Naive Bayes":
        model = GaussianNB()
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=42)

    model.fit(X_train, y_train)

    # Accuracy
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    st.success(f"Model Trained Successfully! Accuracy = {acc:.4f}")

    # Save joblib
    joblib.dump(model, MODEL_PATH)
    st.success(f"Model saved as: {MODEL_PATH}")

# -----------------------------------------
# Prediction Section
# -----------------------------------------
st.header("5️⃣ Predict Using Saved Model")

if Path(MODEL_PATH).exists():
    model = joblib.load(MODEL_PATH)
    st.success("Loaded model.joblib")

    st.write("Upload a CSV to predict")

    pred_file = st.file_uploader("Upload CSV for Prediction", type=["csv"], key="predict_csv")

    if pred_file:
        pred_df = pd.read_csv(pred_file)

        # Preprocess prediction file
        for col in pred_df.select_dtypes(include=["object"]).columns:
            pred_df[col] = le.fit_transform(pred_df[col].astype(str))

        pred_df = pred_df.fillna(0)

        preds = model.predict(pred_df)

        st.subheader("Predictions (0 = Not Survived, 1 = Survived)")
        pred_df["Prediction"] = preds
        st.dataframe(pred_df)

        # Offer download
        pred_df.to_csv("predictions.csv", index=False)
        st.download_button("Download Predictions", data=pred_df.to_csv(), file_name="predictions.csv")
else:
    st.warning("Train the model first before predicting.")
