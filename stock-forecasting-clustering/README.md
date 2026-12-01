# Stock Price Prediction and Cluster Analysis

Final project for SK5009 Advanced Artificial Intelligence, Master of Computational Science, Institut Teknologi Bandung (2026). Completed as a group project.

The project applies two approaches to data from six large tech stocks:

- **Supervised learning:** LSTM and GRU to predict the next day's closing price (`Next_Day_Close`).
- **Unsupervised learning:** K-Means and Self-Organizing Map (SOM) to cluster daily market conditions.

## Dataset

File: `data/data_stock_prices.csv`

- Stocks: AAPL, AMZN, GOOGL, META, MSFT, NVDA
- Period: 2016-02-23 to 2026-01-22
- Size: 14,964 rows (2,494 trading days per stock), 19 columns
- Features: Open, High, Low, Close, Volume, SMA_7, SMA_21, EMA_12, EMA_26, RSI_14, MACD, MACD_Signal, Bollinger_Upper, Bollinger_Lower, Daily_Return, Volatility_7d
- Target: `Next_Day_Close`

## Repository structure

```
.
├── data/
│   └── data_stock_prices.csv
├── notebooks/
│   ├── 01_lstm.ipynb
│   ├── 02_gru.ipynb
│   ├── 03_clustering_kmeans_som.ipynb
│   └── experiments/
│       ├── lstm_baseline.ipynb
│       ├── gru_baseline.ipynb
│       └── lstm_group_norm.ipynb
├── requirements.txt
└── README.md
```

The notebooks in `experiments/` are early trials and are not used for the final results.

## Methods

### Price prediction (LSTM and GRU)

Preprocessing:

1. The `Date` column is converted to `sin(2π · month / 12)` to make it cyclical.
2. Data is split per stock: the first 80% for training, the last 20% for testing.
3. The `Ticker` column is one-hot encoded.
4. Numeric features and the target are normalized with `MinMaxScaler`.
5. Data is reshaped into `N x L x F` sequences with a 30-day lookback.

Model: one LSTM or GRU layer followed by one linear layer.

| Parameter | Value |
|---|---|
| Epochs | 25 |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Loss | MSELoss |
| Optimizer | AdamW |
| Hidden size | 128 |
| Batch size | 16 |

Metrics: RMSE, MAPE, R².

### Market condition clustering (K-Means and SOM)

Seven features: `RSI_14`, `MACD`, `MACD_Signal`, `Volatility_7d`, `Daily_Return`, `SMA_7`, `EMA_12`. Data is normalized to [0, 1]. Both algorithms are implemented from scratch with NumPy.

- **K-Means:** K-Means++ initialization, k = 3 chosen with the Elbow method, 300 max iterations, tolerance 1e-4, seed 42. Clusters are labeled Bullish, Bearish, and Sideways.
- **SOM:** 3 x 3 grid, learning rate 0.5, sigma 1.5, 80 epochs, Gaussian neighborhood. Results are visualized with a U-Matrix.

## Results summary

### Price prediction

R² ranges from 0.92 to 0.99 for both models. LSTM is slightly better than GRU on RMSE and MAPE.

| Ticker | LSTM RMSE | LSTM MAPE | LSTM R² | GRU RMSE | GRU MAPE | GRU R² |
|---|---|---|---|---|---|---|
| AAPL | 5.14 | 0.02 | 0.97 | 7.18 | 0.03 | 0.94 |
| AMZN | 5.89 | 0.02 | 0.93 | 7.61 | 0.03 | 0.89 |
| GOOGL | 4.62 | 0.02 | 0.99 | 7.53 | 0.04 | 0.98 |
| META | 14.94 | 0.02 | 0.98 | 17.59 | 0.02 | 0.97 |
| MSFT | 6.47 | 0.01 | 0.98 | 9.61 | 0.02 | 0.95 |
| NVDA | 6.21 | 0.04 | 0.97 | 7.69 | 0.06 | 0.95 |

Notes:

- META has the highest RMSE because its price is the highest (around 800 dollars). The error is only about 2% of the price.
- NVDA has the highest MAPE (about 3 to 4%), so it is the weakest prediction in relative terms.
- Price columns and their derivatives are almost perfectly correlated, so shuffle-based feature importance is unreliable for those columns.

### Clustering

- K-Means gives three clear clusters. It suits simple daily market-condition signals. The Bullish cluster dominates (about 50 to 58% of days per stock).
- SOM gives a more detailed map. The U-Matrix shows no sharp boundaries between regions, which means market conditions are continuous.
- On the SOM, almost 40% of NVDA trading days fall into a single node. This points to NVDA's extreme and uniform feature profile.
- Both methods consistently detect a three-regime market structure.

## How to run

```bash
git clone <repo-url>
cd <repo-name>
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Open the notebooks in `notebooks/`. The data path in the notebooks is `../data/data_stock_prices.csv`. A GPU is optional. The notebooks use CUDA automatically when available.

## Notes

- Training results can vary slightly between runs because of random weight initialization.
- This project is for academic purposes and is not investment advice.
