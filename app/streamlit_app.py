# streamlit_app.py
import streamlit as st
import pandas as pd
import joblib
import os
from PIL import Image

# -----------------------------
# 1. App title
# -----------------------------
st.title("Retail Sales Analysis Dashboard")
st.write("View sales trends and predict weekly sales for stores & departments.")

# -----------------------------
# 2. Load Random Forest Model
# -----------------------------
model_path = os.path.join('outputs','ml_model','rf_sales_model.pkl')
if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    st.error(f"Model file not found at {model_path}. Please check the path.")

# -----------------------------
# 3. Show Phase 5 plots
# -----------------------------
st.header("Sales Visualizations")
plots_folder = os.path.join('outputs','phase5_store_dept_analysis')
if os.path.exists(plots_folder):
    plot_files = [f for f in os.listdir(plots_folder) if f.endswith(".png")]
    if plot_files:
        for plot_file in plot_files:
            st.subheader(plot_file.replace("_"," ").replace(".png","").title())
            image = Image.open(os.path.join(plots_folder, plot_file))
            st.image(image, use_column_width=True)
    else:
        st.warning(f"No .png files found in {plots_folder}")
else:
    st.warning(f"Plots folder not found at {plots_folder}")

# -----------------------------
# 4. Sales Prediction
# -----------------------------
st.header("Predict Weekly Sales")

store = st.number_input("Store", min_value=1, max_value=111)
dept = st.number_input("Department", min_value=1, max_value=99)
year = st.number_input("Year", min_value=2010, max_value=2012)
month = st.number_input("Month", min_value=1, max_value=12)
week = st.number_input("Week", min_value=1, max_value=52)
day_of_week = st.number_input("Day of Week", min_value=0, max_value=6)

if st.button("Predict"):
    if 'model' in locals():
        input_df = pd.DataFrame([[store, dept, year, month, week, day_of_week]],
                                columns=['Store','Dept','Year','Month','Week','DayOfWeek'])
        prediction = model.predict(input_df)[0]
        st.success(f"Predicted Weekly Sales: {prediction:,.2f}")
    else:
        st.error("Model not loaded. Cannot make prediction.")
