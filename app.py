# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("Advertising.csv")

try:
    df = load_data()

    # Clean column names
    df.columns = df.columns.astype(str).str.strip()

    # Handle different CSV column formats
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # Validate required columns
    required_columns = ["TV", "Sales"]

    if not all(col in df.columns for col in required_columns):
        st.error(f"Required columns missing! Found: {df.columns.tolist()}")
        st.stop()

    # Convert columns to numeric
    df["TV"] = pd.to_numeric(df["TV"], errors="coerce")
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")

    # Clean dataset
    df = df.drop_duplicates()
    df = df.dropna(subset=["TV", "Sales"])

    st.success("Dataset loaded successfully!")

except FileNotFoundError:
    st.error("Advertising.csv not found in repository.")
    st.stop()
