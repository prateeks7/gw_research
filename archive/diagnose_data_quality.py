
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

print("Diagnostics: Checking Data Quality vs Lags")

# 1. Load Data
df = pd.read_csv('data/XGBoost_with_conversion/data_preprocessed.csv')
print(f"Loaded Rows: {len(df):,}")

# 2. Add Time Features (Baseline Style)
df['Date'] = pd.to_datetime(df['Date'])
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['DayOfYear'] = df['Date'].dt.dayofyear
df['Season'] = df['Month'].apply(lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3)
df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)

# 3. Setup Features (NO LAGS)
metadata = ['MonitoringLocationIdentifier', 'Date', 'Latitude', 'Longitude', 'Unit']
target = 'DO'
# Exclude metadata and target
features = [c for c in df.columns if c not in metadata and c != target]

print(f"Features: {features}")

# 4. Train
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training XGBoost (No Lags)...")
model = xgb.XGBRegressor(
    max_depth=7,
    learning_rate=0.05,
    n_estimators=500,
    random_state=42,
    n_jobs=-1,
    tree_method='hist'
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
r2 = r2_score(y_test, preds)

print(f"Diagnostic R² (No Lags): {r2:.5f}")
