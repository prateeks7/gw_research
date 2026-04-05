
import nbformat as nbf

nb = nbf.v4.new_notebook()

nb.cells = [
    nbf.v4.new_markdown_cell("""
# Hybrid Research: Baseline XGBoost + Lag Features (No Imputation)

**Hypothesis**: The previous "Research" model underperformed (0.58 vs 0.61) because **Imputation** introduced noise. XGBoost handles missing values natively and often performs better on raw data.
**Experiment**: We will take the **Exact Baseline Pipeline** (which scored 0.617) and ONLY add Lag Features. No interpolation.
    """),
    nbf.v4.new_code_cell("""
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# 1. Load Baseline Data
FILE_PATH = 'data/XGBoost_with_conversion/data_preprocessed.csv'
print(f"Loading {FILE_PATH}...")
df = pd.read_csv(FILE_PATH)
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(['MonitoringLocationIdentifier', 'Date']).reset_index(drop=True)

print(f"Rows: {len(df):,}")
    """),
    nbf.v4.new_code_cell("""
# 2. Add Time Features (The "Baseline Secret Sauce")
print("Generating Time Features...")
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['DayOfYear'] = df['Date'].dt.dayofyear
df['Season'] = df['Month'].apply(lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3)
df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    """),
    nbf.v4.new_code_cell("""
# 3. Add Lag Features (On RAW Data)
# We accept that if T-1 is missing, the Lag is NaN. XGBoost will handle this.
# We do NOT fill gaps.

lag_targets = ['DO', 'Water_Temp']
print(f"Generating Lags for {lag_targets}...")

df_lags = df.copy()
for col in lag_targets:
    df_lags[f'{col}_lag1'] = df_lags.groupby('MonitoringLocationIdentifier')[col].shift(1)
    df_lags[f'{col}_lag2'] = df_lags.groupby('MonitoringLocationIdentifier')[col].shift(2)

# Drop rows where Targets are missing (Standard practice)
df_lags = df_lags.dropna(subset=['DO'])
print(f"Data Shape after lags: {df_lags.shape}")
    """),
    nbf.v4.new_code_cell("""
# 4. Prepare for XGBoost
metadata = ['MonitoringLocationIdentifier', 'Date', 'Latitude', 'Longitude', 'Unit'] # Exclude non-features
target = 'DO'
features = [c for c in df_lags.columns if c not in metadata and c != target]

print(f"Features ({len(features)}): {features}")

X = df_lags[features]
y = df_lags[target]
sites = df_lags['MonitoringLocationIdentifier']

# 5. Split (Match Baseline Strategy: Randomized Site Holdout? Or Random Split?)
# The user wants to compare to Baseline 0.617 which used:
# "X_train, X_test, y_train, y_test = train_test_split(..., test_size=0.20, random_state=42)" (after holdout removal)
# Let's simple random split 80/20 to be comparable to the "Test" score of 0.617.

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Train: {len(X_train):,}, Test: {len(X_test):,}")
    """),
    nbf.v4.new_code_cell("""
# 6. Train with Baseline Hyperparams
# Baseline used: max_depth=7, learning_rate=0.05, n_estimators=500
print("Training Baseline-Match XGBoost...")

xgb_model = xgb.XGBRegressor(
    max_depth=7,
    learning_rate=0.05,
    n_estimators=500,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    tree_method='hist'
)

xgb_model.fit(X_train, y_train)

preds = xgb_model.predict(X_test)
r2 = r2_score(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))

print("="*40)
print(f"HYBRID MODEL RESULTS (Raw + Lags)")
print("="*40)
print(f"R²:   {r2:.5f}")
print(f"RMSE: {rmse:.5f}")
print("="*40)
print(f"vs Baseline Target: 0.6170")
    """)
]

with open('DO_prediction_Research_HYBRID.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Created DO_prediction_Research_HYBRID.ipynb")
