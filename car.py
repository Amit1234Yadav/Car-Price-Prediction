import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------------
# 1. Load model and training columns
# -----------------------------------
model = joblib.load("car_price_model.pkl")
columns = joblib.load("columns.pkl")  # list of all columns after get_dummies
import streamlit as st  # (already at top, so skip if present)

st.write("DEBUG – first 20 columns:", columns[:20])
st.write("DEBUG – number of columns:", len(columns))

# -----------------------------------
# 2. Work out category options from column names
#    Example column: "model_ C-MAX" or "model_C-MAX"
# -----------------------------------
# Pick only the one-hot columns (those that definitely have an "_")
model_cols = [c for c in columns if c.startswith("model_")]
trans_cols = [c for c in columns if c.startswith("transmission_")]
fuel_cols  = [c for c in columns if c.startswith("fuelType_")]

# Get clean labels for dropdowns (part after the first "_")
model_labels = [c.split("_", 1)[1].strip() for c in model_cols]
trans_labels = [c.split("_", 1)[1].strip() for c in trans_cols]
fuel_labels  = [c.split("_", 1)[1].strip() for c in fuel_cols]


# Create mapping from label -> real column name
model_map = {label: col for label, col in zip(model_labels, model_cols)}
trans_map = {label: col for label, col in zip(trans_labels, trans_cols)}
fuel_map  = {label: col for label, col in zip(fuel_labels,  fuel_cols)}

numeric_cols = ["year", "mileage", "tax", "mpg", "engineSize"]

# -----------------------------------
# 3. Streamlit UI
# -----------------------------------
st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="centered")
st.title("🚗 Car Price Prediction (Using Your Trained Model)")
st.write("Provide car details below and get a predicted price.")

col1, col2 = st.columns(2)

with col1:
    model_name = st.selectbox("Model", model_labels)
    year = st.number_input("Year", min_value=1990, max_value=2030, value=2017)
    transmission = st.selectbox("Transmission", trans_labels)
    fuel_type = st.selectbox("Fuel Type", fuel_labels)

with col2:
    mileage = st.number_input("Mileage", min_value=0, value=15000)
    tax = st.number_input("Tax", min_value=0, value=150)
    mpg = st.number_input("MPG", min_value=0.0, value=50.0)
    engine_size = st.number_input("Engine Size (L)", min_value=0.0, value=1.0, step=0.1)

# -----------------------------------
# 4. Build input row and predict
# -----------------------------------
if st.button("Predict Price"):

    # start with all zeros for every column used in training
    row = pd.DataFrame(np.zeros((1, len(columns))), columns=columns)

    # numeric values
    row.loc[0, "year"] = year
    row.loc[0, "mileage"] = mileage
    row.loc[0, "tax"] = tax
    row.loc[0, "mpg"] = mpg
    row.loc[0, "engineSize"] = engine_size

    # set dummy columns based on selected labels
    model_col = model_map[model_name]
    trans_col = trans_map[transmission]
    fuel_col  = fuel_map[fuel_type]

    row.loc[0, model_col] = 1
    row.loc[0, trans_col] = 1
    row.loc[0, fuel_col]  = 1

    # make prediction
    pred_price = model.predict(row)[0]

    st.success(f"Estimated Car Price: **£{pred_price:,.2f}**")
    st.caption("This is an estimate from your trained ML model, not an exact market value.")
