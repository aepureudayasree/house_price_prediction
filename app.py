
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Correct path for Streamlit Cloud
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "data" / "house_prices.csv"


# ---------------- Load Dataset ----------------
@st.cache_data
def load_default():
    if not DEFAULT_DATA.exists():
        st.error(f"Dataset not found: {DEFAULT_DATA}")
        st.info("Make sure data/house_prices.csv is uploaded to GitHub.")
        st.stop()

    return pd.read_csv(DEFAULT_DATA)


# ---------------- Sidebar ----------------
st.sidebar.title("⚙️ Settings")

uploaded = st.sidebar.file_uploader(
    "Upload your own CSV (optional)",
    type="csv"
)

if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    df = load_default()

if df.empty:
    st.error("The dataset is empty.")
    st.stop()

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

if len(numeric_cols) < 2:
    st.error("Dataset must contain at least two numeric columns.")
    st.stop()

target = st.sidebar.selectbox(
    "Target column",
    numeric_cols,
    index=numeric_cols.index("price") if "price" in numeric_cols
    else len(numeric_cols) - 1
)

default_feats = [c for c in numeric_cols if c != target]

features = st.sidebar.multiselect(
    "Feature columns",
    default_feats,
    default=default_feats
)

test_size = st.sidebar.slider(
    "Test set size", 0.1, 0.5, 0.2, 0.05
)

seed = st.sidebar.number_input(
    "Random seed", value=42, step=1
)

st.title("🏠 House Price Prediction – Linear Regression")

if not features:
    st.warning("Select at least one feature in the sidebar.")
    st.stop()

df = df[features + [target]].dropna()

if len(df) < 5:
    st.error("Not enough valid rows to train the model.")
    st.stop()


# ---------------- Model Training ----------------
@st.cache_resource
def train(data, feats, tgt, test_size, seed):
    X = data[list(feats)]
    y = data[tgt]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed
    )

    model = LinearRegression()
    model.fit(X_tr, y_tr)

    return model, X_tr, X_te, y_tr, y_te


model, X_tr, X_te, y_tr, y_te = train(
    df,
    tuple(features),
    target,
    test_size,
    int(seed)
)

pred = model.predict(X_te)

rmse = np.sqrt(mean_squared_error(y_te, pred))


# ---------------- Tabs ----------------
tab1, tab2, tab3 = st.tabs([
    "📊 Data Explorer",
    "📈 Model Performance",
    "🔮 Predict Price"
])


# ---------------- Tab 1: Data Explorer ----------------
with tab1:

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Features", len(features))
    c3.metric(f"Avg {target}", f"{df[target].mean():,.0f}")

    st.subheader("Sample Data")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Summary Statistics")
    st.dataframe(df.describe().T, use_container_width=True)

    left, right = st.columns(2)

    with left:
        st.subheader("Correlation Heatmap")

        fig = px.imshow(
            df.corr(),
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Feature vs Target")

        xcol = st.selectbox("Feature", features)

        fig = px.scatter(
            df,
            x=xcol,
            y=target,
            opacity=0.5,
            trendline="ols"
        )

        st.plotly_chart(fig, use_container_width=True)


# ---------------- Tab 2: Model Performance ----------------
with tab2:

    r2 = r2_score(y_te, pred)
    mae = mean_absolute_error(y_te, pred)

    m1, m2, m3 = st.columns(3)

    m1.metric("R² Score", f"{r2:.3f}")
    m2.metric("MAE", f"{mae:,.0f}")
    m3.metric("RMSE", f"{rmse:,.0f}")

    left, right = st.columns(2)

    with left:
        st.subheader("Actual vs Predicted")

        res = pd.DataFrame({
            "Actual": y_te,
            "Predicted": pred
        })

        fig = px.scatter(
            res,
            x="Actual",
            y="Predicted",
            opacity=0.6
        )

        lo = res.min().min()
        hi = res.max().max()

        fig.add_shape(
            type="line",
            x0=lo,
            y0=lo,
            x1=hi,
            y1=hi,
            line=dict(color="red", dash="dash")
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Residuals")

        fig = px.histogram(
            y_te - pred,
            nbins=40,
            labels={"value": "Residual"}
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Coefficients")

    coef = pd.DataFrame({
        "Feature": features,
        "Coefficient": model.coef_
    }).sort_values(
        "Coefficient",
        key=abs,
        ascending=False
    )

    st.dataframe(
        coef,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Intercept: {model.intercept_:,.2f}. "
        f"Each coefficient represents the change in {target} "
        "for a one-unit increase in that feature, holding others fixed."
    )


# ---------------- Tab 3: Predict Price ----------------
with tab3:

    st.subheader("Enter House Details")

    cols = st.columns(3)
    inputs = {}

    for i, f in enumerate(features):

        s = df[f]

        is_int = pd.api.types.is_integer_dtype(s)

        lo = s.min()
        hi = s.max()
        mean = s.mean()

        with cols[i % 3]:

            if is_int:
                inputs[f] = st.number_input(
                    f,
                    min_value=int(lo),
                    max_value=int(hi),
                    value=int(round(mean)),
                    step=1
                )

            else:
                inputs[f] = st.number_input(
                    f,
                    min_value=float(lo),
                    max_value=float(hi),
                    value=float(round(mean, 1))
                )

    if st.button("Predict Price", type="primary"):

        value = model.predict(
            pd.DataFrame([inputs])
        )[0]

        st.success(
            f"Estimated {target}: **{value:,.0f}**"
        )

        st.caption(
            f"Typical error range (±1 RMSE): "
            f"{value - rmse:,.0f} – {value + rmse:,.0f}"
        )
