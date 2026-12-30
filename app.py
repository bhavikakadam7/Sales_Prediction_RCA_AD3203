import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Sales Prediction Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Advertising Sales Prediction")
st.markdown("### Simple Linear Regression Machine Learning Project")

st.write(
    "Predict product sales based on TV advertising expenditure."
)

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("Advertising.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error("Advertising.csv not found. Please upload your dataset.")
    uploaded_file = st.file_uploader("Upload Advertising.csv", type=["csv"])

    if uploaded_file is None:
        st.stop()

    df = pd.read_csv(uploaded_file)

# Clean dataset
df = df.drop(columns=["Unnamed: 0"], errors="ignore")
df = df.drop_duplicates().dropna(subset=["TV", "Sales"])

# Dataset overview
st.subheader("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Average Sales", round(df["Sales"].mean(), 2))
col3.metric("Average TV Budget", round(df["TV"].mean(), 2))

st.dataframe(df.head(10), use_container_width=True)

# Correlation
correlation = df["TV"].corr(df["Sales"])

st.metric("TV and Sales Correlation", round(correlation, 3))

# Train model
X = df[["TV"]]
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Model evaluation
st.subheader("2. Model Evaluation")

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

col1, col2, col3, col4 = st.columns(4)

col1.metric("MAE", round(mae, 3))
col2.metric("MSE", round(mse, 3))
col3.metric("RMSE", round(rmse, 3))
col4.metric("R² Score", round(r2, 3))

# Visualization
st.subheader("3. TV Advertising vs Sales")

fig1 = px.scatter(
    df,
    x="TV",
    y="Sales",
    title="TV Advertising Budget vs Sales",
    trendline="ols"
)

st.plotly_chart(fig1, use_container_width=True)

# Actual vs predicted
st.subheader("4. Actual vs Predicted Sales")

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

st.dataframe(results.head(10), use_container_width=True)

# Prediction
st.subheader("5. Sales Prediction")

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

# Model equation
st.subheader("6. Regression Equation")

st.write(
    f"Sales = {model.intercept_:.4f} + "
    f"({model.coef_[0]:.5f} × TV)"
)

st.caption("Developed using Python, Streamlit and Scikit-learn.")
