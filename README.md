# Store Sales Forecasting with LSTM

End-to-end Deep Learning time-series forecasting project on US Furniture store sales (`stores_sales_forecasting.csv`, 2014–2017) using **Long Short-Term Memory (LSTM)** networks, **sliding-window sequences**, **train-only MinMax scaling**, **strict chronological splitting**, and an interactive **Streamlit** web application.

## Key Concepts Implemented
- **LSTM Architecture:** Exact 4-gate LSTM cells (forget, input, candidate cell, output) with Backpropagation Through Time (BPTT), gradient clipping, and Adam optimization (`lstm_model.py`).
- **Chronological Splitting (No Shuffling):** Weekly aggregated sales (208 weeks, Jan 2014 – Dec 2017) split strictly in time order: **70% Train (145 weeks)** / **15% Validation (31 weeks)** / **15% Test (32 weeks)**.
- **Leak-Free Scaling:** `TrainOnlyMinMaxScaler` is fitted **only on the training split** and then applied to validation and test data.
- **Sliding-Window Sequences:** Past `W` weeks of scaled sales predict the next week (`W = 8` for Config A; `W = 12` for Config B).
- **Recursive Multi-Step Forecasting:** Predicts up to 16 weeks into the future interactively in Streamlit.

## Configuration Comparison Results

| Metric | Config A: 1-Layer LSTM (`H=32, W=8`) | Config B: 2-Layer LSTM (`H=48→24, W=12, Drop=0.15`) |
| :--- | :---: | :---: |
| **Validation MAE (USD)** | **$1,915.63** | $2,064.42 |
| **Validation RMSE (USD)** | **$2,673.49** | $2,770.10 |
| **Test MAE (USD)** | $2,690.86 | **$2,567.15** |
| **Test MSE** | 12,957,436.47 | **12,734,889.39** |
| **Test RMSE (USD)** | $3,599.64 | **$3,568.60** |

## Project Structure
```text
sales_lstm_repo/
├── app.py                     # Interactive Streamlit dashboard
├── lstm_model.py              # Pure-NumPy LSTM + Adam + TrainOnlyMinMaxScaler
├── train_lstm.py              # Reproducible training, evaluation & plot script
├── requirements.txt           # Lightweight dependencies for Streamlit Cloud
├── README.md                  # Documentation & deployment guide
├── data/
│   └── stores_sales_forecasting.csv
├── models/
│   ├── config_a_lstm.npz      # Trained Config A weights + scaler
│   ├── config_b_lstm.npz      # Trained Config B weights + scaler
│   └── best_lstm_model.npz    # Best validation checkpoint
└── outputs/
    ├── metrics_comparison.json
    ├── actual_vs_predicted.png
    ├── config_comparison.png
    └── training_loss.png
```

## Run Locally
```bash
pip install -r requirements.txt
python train_lstm.py          # Optional: re-train both configs & regenerate plots
streamlit run app.py          # Launch the interactive web app
```

## Deploy to GitHub & Streamlit Community Cloud
1. Create a new public repository on **GitHub** (e.g., `store-sales-lstm-forecasting`).
2. Extract this folder and push it to GitHub:
   ```bash
   git init
   git add .
   git commit -m "Add LSTM store sales forecasting project and Streamlit app"
   git branch -M main
   git remote add origin https://github.com/<Aimal2003>/store-sales-lstm-forecasting.git
   git push -u origin main
   ```
3. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **New app**, select your repository, set **Main file path** to `app.py`, and click **Deploy**.
