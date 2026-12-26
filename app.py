"""
Interactive Streamlit Web App — US Furniture Store Sales Forecasting (LSTM)
Run locally: streamlit run app.py
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import streamlit as st

from lstm_model import LSTMForecaster

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "stores_sales_forecasting.csv")
METRICS_PATH = os.path.join(BASE_DIR, "outputs", "metrics_comparison.json")
MODEL_A_PATH = os.path.join(BASE_DIR, "models", "config_a_lstm.npz")
MODEL_B_PATH = os.path.join(BASE_DIR, "models", "config_b_lstm.npz")

st.set_page_config(
    page_title="Store Sales LSTM Forecaster",
    page_icon="📈",
    layout="wide",
)


@st.cache_data
def load_data_and_metrics():
    df = pd.read_csv(DATA_PATH, encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    weekly = (
        df.set_index("Order Date")["Sales"]
        .resample("W")
        .sum()
        .reset_index()
        .rename(columns={"Order Date": "Date", "Sales": "Sales"})
    )
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return df, weekly, metrics


@st.cache_resource
def load_models():
    m_a, sc_a, w_a = LSTMForecaster.load(MODEL_A_PATH)
    m_b, sc_b, w_b = LSTMForecaster.load(MODEL_B_PATH)
    return (m_a, sc_a, w_a), (m_b, sc_b, w_b)


def recursive_forecast(model, scaler, last_window_raw: np.ndarray, horizon: int) -> np.ndarray:
    buf = list(scaler.transform(last_window_raw))
    preds = []
    w = len(buf)
    for _ in range(horizon):
        x_in = np.array(buf[-w:], dtype=np.float64).reshape(1, w, 1)
        nxt = float(model.predict(x_in)[0])
        preds.append(nxt)
        buf.append(nxt)
    return np.maximum(0.0, scaler.inverse_transform(np.array(preds)))


df_raw, weekly, summary = load_data_and_metrics()
(model_a, scaler_a, win_a), (model_b, scaler_b, win_b) = load_models()

st.title("📈 Store Sales Forecasting with LSTM")
st.caption(
    "US Furniture Store Sales (2014–2017) · Chronological Split · "
    "Train-Only MinMax Scaling · Sliding-Window Sequences · Two LSTM Configurations"
)

# Sidebar controls
st.sidebar.header("Forecast Controls")
selected_cfg = st.sidebar.radio(
    "Select LSTM Configuration",
    ["Config A: Single-Layer LSTM (H=32, W=8)", "Config B: Stacked 2-Layer LSTM (H=48→24, W=12)"],
    index=1,
)
horizon = st.sidebar.slider("Future Forecast Horizon (Weeks)", min_value=1, max_value=16, value=8)
history_weeks = st.sidebar.slider("Recent Historical Weeks to Show", min_value=16, max_value=104, value=40)

is_a = selected_cfg.startswith("Config A")
active_model, active_scaler, active_w = (model_a, scaler_a, win_a) if is_a else (model_b, scaler_b, win_b)
active_key = "config_a" if is_a else "config_b"
test_m = summary[active_key]["test_metrics"]
val_m = summary[active_key]["val_metrics"]

# KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Test MAE (USD)", f"${test_m['MAE']:,.2f}", help="Mean Absolute Error on unseen test weeks")
c2.metric("Test RMSE (USD)", f"${test_m['RMSE']:,.2f}", help="Root Mean Squared Error on unseen test weeks")
c3.metric("Test MSE", f"{test_m['MSE']:,.0f}", help="Mean Squared Error on unseen test weeks")
c4.metric("Validation RMSE (USD)", f"${val_m['RMSE']:,.2f}", help="Validation RMSE used for model selection")

tab1, tab2, tab3 = st.tabs(["🔮 Future Forecast", "📊 Actual vs. Predicted", "⚖️ Model Comparison"])

with tab1:
    st.subheader(f"{horizon}-Week Future Sales Forecast ({'Config A' if is_a else 'Config B'})")
    last_w = weekly["Sales"].values[-active_w:]
    fut_vals = recursive_forecast(active_model, active_scaler, last_w, horizon)
    last_date = weekly["Date"].iloc[-1]
    fut_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, horizon + 1)]

    recent = weekly.tail(history_weeks)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(recent["Date"], recent["Sales"], label="Historical Weekly Sales", color="#0F172A", linewidth=2)
    ax.plot(fut_dates, fut_vals, label=f"{horizon}-Week LSTM Forecast", color="#D97706", linewidth=2.4, linestyle="--", marker="o")
    ax.axvline(last_date, color="#94A3B8", linestyle=":", linewidth=1.2)
    ax.set_ylabel("Weekly Sales (USD)")
    ax.set_xlabel("Week Ending Date")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=25)
    ax.legend(frameon=False)
    st.pyplot(fig)
    plt.close(fig)

    forecast_df = pd.DataFrame({
        "Week Ending": [d.strftime("%Y-%m-%d") for d in fut_dates],
        "Predicted Sales (USD)": [round(float(v), 2) for v in fut_vals],
    })
    st.dataframe(forecast_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Held-Out Test Set: Actual vs. Predicted Weekly Sales")
    pred_df = pd.DataFrame(summary["test_predictions"])
    pred_df["date"] = pd.to_datetime(pred_df["date"])

    fig2, ax2 = plt.subplots(figsize=(10, 4.2))
    ax2.plot(pred_df["date"], pred_df["actual"], label="Actual Sales", color="#0F172A", linewidth=2.2, marker="o", markersize=4)
    ax2.plot(pred_df["date"], pred_df["pred_config_a"], label="Config A Predicted", color="#2563EB", linewidth=1.8, linestyle="--")
    ax2.plot(pred_df["date"], pred_df["pred_config_b"], label="Config B Predicted", color="#0D9488", linewidth=1.8, linestyle="-.")
    ax2.set_ylabel("Weekly Sales (USD)")
    ax2.set_xlabel("Test Week Ending Date")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=25)
    ax2.legend(frameon=False)
    st.pyplot(fig2)
    plt.close(fig2)

    st.dataframe(
        pred_df.assign(date=pred_df["date"].dt.strftime("%Y-%m-%d")).rename(columns={
            "date": "Week Ending",
            "actual": "Actual (USD)",
            "pred_config_a": "Config A (USD)",
            "pred_config_b": "Config B (USD)",
        }),
        use_container_width=True,
        hide_index=True,
    )

with tab3:
    st.subheader("Configuration A vs. Configuration B")
    comp_df = pd.DataFrame([
        {
            "Configuration": "Config A (Single-Layer LSTM)",
            "Architecture": "1 LSTM layer (32 units), Dropout 0.0",
            "Window (Weeks)": 8,
            "Val RMSE ($)": summary["config_a"]["val_metrics"]["RMSE"],
            "Test MAE ($)": summary["config_a"]["test_metrics"]["MAE"],
            "Test MSE": summary["config_a"]["test_metrics"]["MSE"],
            "Test RMSE ($)": summary["config_a"]["test_metrics"]["RMSE"],
        },
        {
            "Configuration": "Config B (Stacked 2-Layer LSTM)",
            "Architecture": "2 LSTM layers (48 → 24 units), Dropout 0.15",
            "Window (Weeks)": 12,
            "Val RMSE ($)": summary["config_b"]["val_metrics"]["RMSE"],
            "Test MAE ($)": summary["config_b"]["test_metrics"]["MAE"],
            "Test MSE": summary["config_b"]["test_metrics"]["MSE"],
            "Test RMSE ($)": summary["config_b"]["test_metrics"]["RMSE"],
        },
    ])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    loss_img = os.path.join(BASE_DIR, "outputs", "training_loss.png")
    if os.path.exists(loss_img):
        st.image(loss_img, caption="Training vs. Validation MSE Loss Convergence", use_container_width=True)
