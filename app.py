
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -------------------------------------------------
# 1. PAGE CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="Advertising Sales Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Advertising Sales Prediction")
st.subheader("Simple Linear Regression Machine Learning Project")

st.markdown(
    "Predict product sales based on TV advertising expenditure."
)

st.divider()

# -------------------------------------------------
# 2. LOAD DATASET
# -------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("Advertising.csv")

try:
    df = load_data()

except FileNotFoundError:
    st.error("Advertising.csv not found in repository.")
    uploaded_file = st.file_uploader(
        "Upload Advertising.csv",
        type=["csv"]
    )

    if uploaded_file is None:
        st.stop()

    df = pd.read_csv(uploaded_file)

# -------------------------------------------------
# 3. DATA CLEANING
# -------------------------------------------------
# Normalize all column names
df.columns = df.columns.astype(str).str.strip().str.lower()

# Rename columns consistently
df = df.rename(columns={
    "tv": "TV",
    "radio": "Radio",
    "newspaper": "Newspaper",
    "sales": "Sales"
})

# Remove unnecessary index columns
df = df.loc[:, ~df.columns.str.contains("^unnamed")]

# Verify required columns
required_columns = ["TV", "Sales"]

if not all(col in df.columns for col in required_columns):
    st.error(f"Required columns missing! Found: {df.columns.tolist()}")
    st.stop()

# Convert required columns to numeric
df["TV"] = pd.to_numeric(df["TV"], errors="coerce")
df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")

# Remove duplicates and missing values
df = df.drop_duplicates()
df = df.dropna(subset=["TV", "Sales"])

if len(df) < 5:
    st.error("Not enough valid records to train the model.")
    st.stop()

st.success("Dataset loaded and cleaned successfully!")

st.write("Available columns:", df.columns.tolist())
# -------------------------------------------------
# 4. DATASET OVERVIEW
# -------------------------------------------------

st.header("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))

col2.metric(
    "Average Sales",
    round(df["Sales"].mean(), 2)
)

col3.metric(
    "Average TV Budget",
    round(df["TV"].mean(), 2)
)

st.write("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

with st.expander("View Statistical Summary"):
    st.dataframe(df.describe(), use_container_width=True)

# -------------------------------------------------
# 5. CORRELATION ANALYSIS
# -------------------------------------------------

st.header("2. Correlation Analysis")

correlation = df["TV"].corr(df["Sales"])

st.metric(
    "TV and Sales Correlation",
    round(correlation, 3)
)

# -------------------------------------------------
# 6. TRAIN TEST SPLIT
# -------------------------------------------------

X = df[["TV"]]
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -------------------------------------------------
# 7. MODEL TRAINING
# -------------------------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# -------------------------------------------------
# 8. MODEL EVALUATION
# -------------------------------------------------

st.header("3. Model Evaluation")

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

col1, col2, col3, col4 = st.columns(4)

col1.metric("MAE", round(mae, 3))
col2.metric("MSE", round(mse, 3))
col3.metric("RMSE", round(rmse, 3))
col4.metric("R² Score", round(r2, 3))

# -------------------------------------------------
# 9. TV VS SALES VISUALIZATION
# -------------------------------------------------

st.header("4. Data Visualization")

fig1 = px.scatter(
    df,
    x="TV",
    y="Sales",
    trendline="ols",
    title="TV Advertising Budget vs Sales",
    labels={
        "TV": "TV Advertising Budget",
        "Sales": "Product Sales"
    }
)

st.plotly_chart(fig1, use_container_width=True)

# -------------------------------------------------
# 10. ACTUAL VS PREDICTED
# -------------------------------------------------

st.subheader("Actual vs Predicted Sales")

results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

fig2 = px.scatter(
    results,
    x="Actual Sales",
    y="Predicted Sales",
    title="Actual vs Predicted Sales"
)

st.plotly_chart(fig2, use_container_width=True)

st.dataframe(
    results.head(10),
    use_container_width=True
)

# -------------------------------------------------
# 11. SALES PREDICTION
# -------------------------------------------------

st.header("5. Sales Prediction")

budget = st.number_input(
    "Enter TV Advertising Budget",
    min_value=0.0,
    max_value=1000.0,
    value=150.0,
    step=10.0
)

if st.button("Predict Sales", type="primary"):

    predicted_sales = model.predict(
        pd.DataFrame({"TV": [budget]})
    )

    st.success(
        f"Predicted Sales: {predicted_sales[0]:.2f}"
    )

# -------------------------------------------------
# 12. REGRESSION EQUATION
# -------------------------------------------------

st.header("6. Regression Equation")

st.code(
    f"Sales = {model.intercept_:.4f} "
    f"+ ({model.coef_[0]:.5f} × TV)"
)

st.write("Independent Variable: TV")
st.write("Dependent Variable: Sales")

# -------------------------------------------------
# 13. FOOTER
# -------------------------------------------------

st.divider()

st.caption(
    "Advertising Sales Prediction | "
    "Python | Pandas | Scikit-learn | Streamlit"
)
