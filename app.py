
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Sales Prediction & RCA",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Prediction & Root Cause Analysis")
st.markdown(
    "Predict sales, analyze trends and identify "
    "the factors influencing sales performance."
)


# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Sales Prediction",
        "Root Cause Analysis",
        "Dataset Analysis"
    ]
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Sales Dataset",
    type=["csv"]
)


# --------------------------------
# DATA LOADING
# --------------------------------

@st.cache_data
def load_data(file):
    return pd.read_csv(file)


if uploaded_file is not None:
    df = load_data(uploaded_file)

    st.sidebar.success("Dataset uploaded successfully!")

else:
    df = None
    st.warning("Please upload your sales CSV dataset to continue.")
    st.stop()


# --------------------------------
# DATA VALIDATION
# --------------------------------

st.sidebar.write("Rows:", df.shape[0])
st.sidebar.write("Columns:", df.shape[1])

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()


# --------------------------------
# DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.header("Sales Dashboard")

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", len(df))

    with col2:
        st.metric("Total Columns", len(df.columns))

    with col3:
        st.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if numeric_columns:
        selected_column = st.selectbox(
            "Select Metric",
            numeric_columns
        )

        fig = px.histogram(
            df,
            x=selected_column,
            title=f"Distribution of {selected_column}"
        )

        st.plotly_chart(fig, use_container_width=True)


# --------------------------------
# SALES PREDICTION
# --------------------------------

elif page == "Sales Prediction":

    st.header("Sales Prediction")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numeric_columns) < 2:
        st.error("At least two numeric columns are required.")
        st.stop()

    target = st.selectbox(
        "Select Sales Target Column",
        numeric_columns
    )

    features = [
        col for col in numeric_columns
        if col != target
    ]

    selected_features = st.multiselect(
        "Select Prediction Features",
        features,
        default=features
    )

    if st.button("Train Model & Predict"):

        if not selected_features:
            st.error("Select at least one feature.")
            st.stop()

        model_data = df[selected_features + [target]].dropna()

        if len(model_data) < 5:
            st.error("Not enough valid records to train the model.")
            st.stop()

        X = model_data[selected_features]
        y = model_data[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        st.success("Model trained successfully!")

        col1, col2 = st.columns(2)

        col1.metric("Mean Absolute Error", f"{mae:.2f}")
        col2.metric("R² Score", f"{r2:.3f}")

        results = pd.DataFrame({
            "Actual Sales": y_test.values,
            "Predicted Sales": predictions
        })

        st.subheader("Prediction Results")
        st.dataframe(results, use_container_width=True)

        fig = px.scatter(
            results,
            x="Actual Sales",
            y="Predicted Sales",
            title="Actual vs Predicted Sales"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.session_state["sales_model"] = model
        st.session_state["sales_features"] = selected_features


# --------------------------------
# ROOT CAUSE ANALYSIS
# --------------------------------

elif page == "Root Cause Analysis":

    st.header("Root Cause Analysis")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numeric_columns) < 2:
        st.error("RCA requires at least two numeric columns.")
        st.stop()

    target = st.selectbox(
        "Select Sales Metric",
        numeric_columns
    )

    if st.button("Analyze Root Causes"):

        analysis = df[numeric_columns].corr()[target]

        analysis = analysis.drop(target).dropna()

        analysis = analysis.sort_values(
            key=abs,
            ascending=False
        )

        st.subheader("Factors Associated With Sales")

        st.dataframe(
            analysis.rename("Correlation"),
            use_container_width=True
        )

        fig = px.bar(
            x=analysis.index,
            y=analysis.values,
            title="Correlation of Features with Sales",
            labels={
                "x": "Features",
                "y": "Correlation"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

        if not analysis.empty:
            strongest = analysis.index[0]

            st.info(
                f"Strongest correlated factor: {strongest} "
                f"(correlation: {analysis.iloc[0]:.3f})"
            )

        st.warning(
            "Correlation indicates association, not proof of causation. "
            "This is preliminary RCA, not a confirmed root-cause diagnosis."
        )


# --------------------------------
# DATASET ANALYSIS
# --------------------------------

elif page == "Dataset Analysis":

    st.header("Dataset Analysis")

    st.subheader("Dataset Information")

    st.write("Shape:", df.shape)

    st.subheader("Column Data Types")

    st.dataframe(
        df.dtypes.astype(str).rename("Data Type"),
        use_container_width=True
    )

    st.subheader("Missing Values")

    missing = df.isnull().sum()

    st.dataframe(
        missing.rename("Missing Values"),
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "Sales Prediction & Root Cause Analysis | "
    "Machine Learning + Streamlit Dashboard"
)
