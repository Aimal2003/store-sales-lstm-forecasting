"""
End-to-End Training & Evaluation Pipeline for US Furniture Store Sales Forecasting.
Implements:
  - Weekly time-series aggregation from order-level records
  - Strict chronological train / validation / test split (70% / 15% / 15%)
  - MinMaxScaler fitted strictly on training data (zero data leakage)
  - Sliding-window sequence generation
  - Comparison of two LSTM configurations (Config A vs Config B)
  - MAE, MSE, RMSE on original USD scale + Actual vs. Predicted & Comparison plots
  - Multi-step future forecasting (next 8 weeks)
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from lstm_model import LSTMForecaster, TrainOnlyMinMaxScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "stores_sales_forecasting.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def load_weekly_series(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    # Aggregate to weekly total sales (week ending Sunday)
    weekly = (
        df.set_index("Order Date")["Sales"]
        .resample("W")
        .sum()
        .reset_index()
        .rename(columns={"Order Date": "Date", "Sales": "Sales"})
    )
    return weekly


def make_sliding_windows(series_1d: np.ndarray, window: int):
    X, y = [], []
    for i in range(window, len(series_1d)):
        X.append(series_1d[i - window:i])
        y.append(series_1d[i])
    X = np.array(X, dtype=np.float64)[..., np.newaxis]  # (N, W, 1)
    y = np.array(y, dtype=np.float64)
    return X, y


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    return {"MAE": round(mae, 2), "MSE": round(mse, 2), "RMSE": round(rmse, 2)}


def run_config(weekly: pd.DataFrame, cfg: dict):
    values = weekly["Sales"].values.astype(np.float64)
    dates = weekly["Date"].values
    n_total = len(values)

    # Strict chronological split: 70% train, 15% validation, 15% test
    train_end = int(n_total * 0.70)
    val_end = int(n_total * 0.85)

    train_raw = values[:train_end]
    val_raw = values[train_end:val_end]
    test_raw = values[val_end:]

    # Fit scaler STRICTLY on training data
    scaler = TrainOnlyMinMaxScaler().fit(train_raw)
    all_scaled = scaler.transform(values)

    W = cfg["window"]
    X_all, y_all = make_sliding_windows(all_scaled, W)
    # Sequence i predicts target at index (i + W)
    target_indices = np.arange(W, n_total)

    train_mask = target_indices < train_end
    val_mask = (target_indices >= train_end) & (target_indices < val_end)
    test_mask = target_indices >= val_end

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]
    test_dates = dates[target_indices[test_mask]]

    model = LSTMForecaster(
        input_dim=1,
        hidden_dims=cfg["hidden_dims"],
        dropout=cfg["dropout"],
        seed=42,
    )
    history = model.fit(
        X_train, y_train, X_val, y_val,
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["lr"],
    )

    y_val_pred_usd = np.maximum(0.0, scaler.inverse_transform(model.predict(X_val)))
    y_val_true_usd = scaler.inverse_transform(y_val)
    val_metrics = evaluate_metrics(y_val_true_usd, y_val_pred_usd)

    y_test_pred_usd = np.maximum(0.0, scaler.inverse_transform(model.predict(X_test)))
    y_test_true_usd = scaler.inverse_transform(y_test)
    test_metrics = evaluate_metrics(y_test_true_usd, y_test_pred_usd)

    return {
        "cfg": cfg,
        "model": model,
        "scaler": scaler,
        "history": history,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_dates": test_dates,
        "y_test_true": y_test_true_usd,
        "y_test_pred": y_test_pred_usd,
        "split_info": {
            "total_weeks": int(n_total),
            "train_weeks": int(train_end),
            "val_weeks": int(val_end - train_end),
            "test_weeks": int(n_total - val_end),
            "train_sequences": int(len(X_train)),
            "val_sequences": int(len(X_val)),
            "test_sequences": int(len(X_test)),
            "train_date_range": f"{pd.Timestamp(dates[0]).strftime('%Y-%m-%d')} to {pd.Timestamp(dates[train_end-1]).strftime('%Y-%m-%d')}",
            "val_date_range": f"{pd.Timestamp(dates[train_end]).strftime('%Y-%m-%d')} to {pd.Timestamp(dates[val_end-1]).strftime('%Y-%m-%d')}",
            "test_date_range": f"{pd.Timestamp(dates[val_end]).strftime('%Y-%m-%d')} to {pd.Timestamp(dates[-1]).strftime('%Y-%m-%d')}",
        },
    }


def recursive_forecast(model: LSTMForecaster, scaler: TrainOnlyMinMaxScaler, last_window_raw: np.ndarray, horizon: int) -> np.ndarray:
    buf = list(scaler.transform(last_window_raw))
    preds_scaled = []
    W = len(buf)
    for _ in range(horizon):
        x_in = np.array(buf[-W:], dtype=np.float64).reshape(1, W, 1)
        nxt = float(model.predict(x_in)[0])
        preds_scaled.append(nxt)
        buf.append(nxt)
    return np.maximum(0.0, scaler.inverse_transform(np.array(preds_scaled)))


def main():
    weekly = load_weekly_series(DATA_PATH)
    print(f"Loaded weekly series: {len(weekly)} weeks ({weekly['Date'].min().date()} to {weekly['Date'].max().date()})")
    print(f"Weekly Sales stats: mean=${weekly['Sales'].mean():.2f}, median=${weekly['Sales'].median():.2f}, std=${weekly['Sales'].std():.2f}")

    config_a = {
        "name": "Config A: Single-Layer LSTM",
        "short_name": "Config A (1-Layer, W=8)",
        "hidden_dims": [32],
        "window": 8,
        "dropout": 0.0,
        "lr": 0.005,
        "epochs": 140,
        "batch_size": 16,
    }
    config_b = {
        "name": "Config B: Stacked 2-Layer LSTM + Dropout",
        "short_name": "Config B (2-Layer, W=12)",
        "hidden_dims": [48, 24],
        "window": 12,
        "dropout": 0.15,
        "lr": 0.004,
        "epochs": 160,
        "batch_size": 16,
    }

    res_a = run_config(weekly, config_a)
    res_b = run_config(weekly, config_b)

    print("\n--- Config A (Single-Layer LSTM, H=32, W=8) ---")
    print("Val Metrics:", res_a["val_metrics"])
    print("Test Metrics:", res_a["test_metrics"])

    print("\n--- Config B (Stacked 2-Layer LSTM, H=[48,24], W=12, Drop=0.15) ---")
    print("Val Metrics:", res_b["val_metrics"])
    print("Test Metrics:", res_b["test_metrics"])

    # Select winner by Validation RMSE (proper ML practice!)
    winner = res_a if res_a["val_metrics"]["RMSE"] <= res_b["val_metrics"]["RMSE"] else res_b
    winner_key = "Config A" if winner is res_a else "Config B"
    print(f"\nWinner (by Validation RMSE): {winner_key} — {winner['cfg']['name']}")

    # Save models
    res_a["model"].save(os.path.join(MODEL_DIR, "config_a_lstm.npz"), res_a["scaler"], config_a["window"])
    res_b["model"].save(os.path.join(MODEL_DIR, "config_b_lstm.npz"), res_b["scaler"], config_b["window"])
    winner["model"].save(os.path.join(MODEL_DIR, "best_lstm_model.npz"), winner["scaler"], winner["cfg"]["window"])

    # 8-week future forecast using winner
    horizon = 8
    last_w = weekly["Sales"].values[-winner["cfg"]["window"]:]
    future_preds = recursive_forecast(winner["model"], winner["scaler"], last_w, horizon)
    last_date = weekly["Date"].iloc[-1]
    future_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, horizon + 1)]
    forecast_rows = [
        {"date": d.strftime("%Y-%m-%d"), "predicted_sales_usd": round(float(v), 2)}
        for d, v in zip(future_dates, future_preds)
    ]

    # Save metrics & predictions JSON
    summary = {
        "dataset": {
            "file": "stores_sales_forecasting.csv",
            "raw_rows": 2121,
            "raw_cols": 21,
            "weekly_points": int(len(weekly)),
            "date_start": weekly["Date"].min().strftime("%Y-%m-%d"),
            "date_end": weekly["Date"].max().strftime("%Y-%m-%d"),
            "weekly_mean_usd": round(float(weekly["Sales"].mean()), 2),
            "weekly_std_usd": round(float(weekly["Sales"].std()), 2),
        },
        "split_info": res_a["split_info"],
        "config_a": {
            "params": config_a,
            "val_metrics": res_a["val_metrics"],
            "test_metrics": res_a["test_metrics"],
        },
        "config_b": {
            "params": config_b,
            "val_metrics": res_b["val_metrics"],
            "test_metrics": res_b["test_metrics"],
        },
        "winner": winner_key,
        "winner_name": winner["cfg"]["name"],
        "test_predictions": [
            {
                "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                "actual": round(float(a), 2),
                "pred_config_a": round(float(pa), 2),
                "pred_config_b": round(float(pb), 2),
            }
            for d, a, pa, pb in zip(
                res_a["test_dates"], res_a["y_test_true"], res_a["y_test_pred"], res_b["y_test_pred"]
            )
        ],
        "future_8w_forecast": forecast_rows,
    }
    with open(os.path.join(OUT_DIR, "metrics_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # --- Plot 1: Actual vs Predicted (Test Set + 8-Week Forecast) ---
    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.9})
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=220, constrained_layout=True)
    t_dates = pd.to_datetime(res_a["test_dates"])
    ax.plot(t_dates, res_a["y_test_true"], label="Actual Weekly Sales", color="#0F172A", linewidth=2.2, marker="o", markersize=4)
    ax.plot(t_dates, res_a["y_test_pred"], label=f"Config A (RMSE ${res_a['test_metrics']['RMSE']:,.0f})", color="#2563EB", linewidth=1.8, linestyle="--", marker="s", markersize=3.5)
    ax.plot(t_dates, res_b["y_test_pred"], label=f"Config B (RMSE ${res_b['test_metrics']['RMSE']:,.0f})", color="#0D9488", linewidth=1.8, linestyle="-.", marker="^", markersize=3.5)
    ax.plot(future_dates, future_preds, label=f"8-Week Forecast ({winner_key})", color="#D97706", linewidth=2.2, linestyle=":", marker="D", markersize=4)
    ax.axvline(t_dates[-1], color="#94A3B8", linestyle="--", linewidth=1.0)
    ax.set_title("Held-Out Test Set: Actual vs. Predicted Weekly Furniture Sales (USD)", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    ax.set_ylabel("Weekly Sales (USD)", fontsize=10, color="#334155")
    ax.set_xlabel("Week Ending Date", fontsize=10, color="#334155")
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False, fontsize=9.5)
    fig.savefig(os.path.join(OUT_DIR, "actual_vs_predicted.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: Training & Validation Loss Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=220, constrained_layout=True)
    for ax, res, col in [(axes[0], res_a, "#2563EB"), (axes[1], res_b, "#0D9488")]:
        ep = range(1, len(res["history"]["train_loss"]) + 1)
        ax.plot(ep, res["history"]["train_loss"], label="Train MSE (scaled)", color=col, linewidth=1.8)
        ax.plot(ep, res["history"]["val_loss"], label="Val MSE (scaled)", color="#D97706", linewidth=1.8, linestyle="--")
        ax.set_title(res["cfg"]["short_name"], fontsize=10.5, fontweight="bold", color="#0F172A")
        ax.set_xlabel("Epoch", fontsize=9.5)
        ax.set_ylabel("Scaled MSE Loss", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Training vs. Validation Loss Convergence", fontsize=11.5, fontweight="bold", color="#0F172A")
    fig.savefig(os.path.join(OUT_DIR, "training_loss.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 3: Configuration Comparison Bar Chart (MAE & RMSE) ---
    fig, ax = plt.subplots(figsize=(6.8, 3.4), dpi=220, constrained_layout=True)
    metrics_labels = ["Test MAE (USD)", "Test RMSE (USD)"]
    vals_a = [res_a["test_metrics"]["MAE"], res_a["test_metrics"]["RMSE"]]
    vals_b = [res_b["test_metrics"]["MAE"], res_b["test_metrics"]["RMSE"]]
    x = np.arange(len(metrics_labels))
    w = 0.34
    b1 = ax.bar(x - w/2, vals_a, width=w, label="Config A: 1-Layer LSTM (H=32, W=8)", color="#2563EB")
    b2 = ax.bar(x + w/2, vals_b, width=w, label="Config B: 2-Layer LSTM (H=48→24, W=12)", color="#0D9488")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"${h:,.0f}", xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels, fontsize=10)
    ax.set_ylabel("Error in USD (Lower is Better)", fontsize=10)
    ax.set_title("Test-Set Error Comparison: Config A vs. Config B", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.set_ylim(0, max(vals_a + vals_b) * 1.22)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9.5)
    fig.savefig(os.path.join(OUT_DIR, "config_comparison.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("Saved all models, metrics JSON, and 3 plots successfully.")


if __name__ == "__main__":
    main()
