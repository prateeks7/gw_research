
import nbformat as nbf

nb = nbf.v4.new_notebook()

nb.cells = [
    nbf.v4.new_markdown_cell("""
# Temporal Research & Advanced Imputation Phase
## Investigating Time-Series Dynamics in Groundwater DO

**Objective**: To execute three specific research experiments aimed at capturing temporal dependencies and handling sparsity in groundwater data.

**Key Experiments:**
1.  **Imputation & MLP**: Can we improve Neural Network performance by "completing" the time series using site-specific Linear Interpolation -> Forward Fill -> Backward Fill?
2.  **Lagged Features**: Does adding historical context ($t-1, t-2, t-3$) improve predictive power for both MLP and XGBoost models?
3.  **Pure Forecasting**: Can we predict future DO levels ($t$) using *only* past data ($t-k$), removing all contemporaneous features?

**Data Source**: `data/XGBoost_with_conversion/data_preprocessed.csv` (Baseline preprocessed data with 8 key analytes).
    """),
    nbf.v4.new_code_cell("""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print('✓ Libraries imported')
    """),
    nbf.v4.new_markdown_cell("""
## 1. Data Loading & Initial Prep
We load the clean baseline dataset (240k rows) which has already been filtered, pivoted, and converted.
    """),
    nbf.v4.new_code_cell("""
# Load Baseline Data
FILE_PATH = 'data/XGBoost_with_conversion/data_preprocessed.csv'
print(f"Loading {FILE_PATH}...")
df = pd.read_csv(FILE_PATH)

# Ensure Date is datetime
df['Date'] = pd.to_datetime(df['Date'])

# Sort by Site and Date (Critical for temporal ops)
df = df.sort_values(['MonitoringLocationIdentifier', 'Date']).reset_index(drop=True)

print(f"Loaded {len(df):,} rows.")
print(f"Unique Sites: {df['MonitoringLocationIdentifier'].nunique():,}")
print(f"Date Range: {df['Date'].min()} to {df['Date'].max()}")
    """),
    nbf.v4.new_markdown_cell("""
## Experiment 1: Advanced Imputation Strategy
**Hypothesis**: Neural Networks (MLP) struggle with missing values compared to XGBoost. Filling gaps intelligently might unlock MLP performance.

**Strategy**:
1.  **Group by Site**: Imputation must respect site boundaries.
2.  **Linear Interpolation**: Fill gaps between known points (assumes smooth transitions).
3.  **Forward Fill (ffill)**: Propagate last known value forward (persistence).
4.  **Backward Fill (bfill)**: Fill initial gaps with first known value.
    """),
    nbf.v4.new_code_cell("""
# Select numeric columns for imputation
# Exclude metadata like Site, Date, Lat, Lon (Lat/Lon are static per site usually, but let's be safe)
metadata_cols = ['MonitoringLocationIdentifier', 'Date', 'Latitude', 'Longitude']
feature_cols = [c for c in df.columns if c not in metadata_cols]

print("Applying Site-Specific Imputation...")
print("Strategy: Linear Interp -> FFill -> BFill")

# Function to impute per group
def impute_group(group):
    # Sort just in case
    g = group.sort_values('Date')
    # Interpolate numeric features
    # limit_direction='both' handles ends? No, linear only handles between.
    g[feature_cols] = g[feature_cols].interpolate(method='linear', limit_direction='both')
    # FFill remaining
    g[feature_cols] = g[feature_cols].ffill()
    # BFill remaining (for starts)
    g[feature_cols] = g[feature_cols].bfill()
    return g

# Apply (This can be slow on 240k rows / 70k groups, but needed)
# optimizing: reset index after sort
df_imputed = df.groupby('MonitoringLocationIdentifier', group_keys=True).apply(impute_group).reset_index(drop=True)

# Check nulls
nulls_after = df_imputed[feature_cols].isna().sum().sum()
print(f"Null values after site-imputation: {nulls_after}")

# Remaining nulls are sites that have 100% missing for a feature. 
# We fill these with global median (safe fallback)
if nulls_after > 0:
    print("Filling remaining static nulls with global medians...")
    for col in feature_cols:
        med = df_imputed[col].median()
        df_imputed[col] = df_imputed[col].fillna(med)

print("✓ Imputation Complete.")
    """),
    nbf.v4.new_markdown_cell("""
### 1.1 MLP Training on Imputed Data
Now we train an MLP Regressor on this fully dense dataset.
    """),
    nbf.v4.new_code_cell("""
# Prepare Feature Set
target = 'DO'
features = [c for c in feature_cols if c != target]

X = df_imputed[features]
y = df_imputed[target]

# Split (Random for MLP baseline comparability)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

# Scale (Critical for MLP)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training MLP (Imputed Data)...")
mlp = MLPRegressor(
    hidden_layer_sizes=(128, 64), 
    activation='relu', 
    solver='adam', 
    max_iter=200,
    random_state=RANDOM_STATE,
    early_stopping=True
)
mlp.fit(X_train_scaled, y_train)

# Evaluate
preds = mlp.predict(X_test_scaled)
r2_mlp = r2_score(y_test, preds)
rmse_mlp = np.sqrt(mean_squared_error(y_test, preds))

print(f"MLP (Imputed) Results:")
print(f"  R²: {r2_mlp:.4f}")
print(f"  RMSE: {rmse_mlp:.4f}")
    """),
    nbf.v4.new_markdown_cell("""
## Experiment 2: Lagged Features
**Hypothesis**: Water chemistry has "memory". Yesterday's DO and Temperature strongly influence today's state.

**Strategy**:
1.  Generate `DO_lag_1`, `Water_Temp_lag_1` (1 sample back).
2.  Also try lags 2 and 3 if density permits.
3.  Note: "Lag 1" here means "Previous Sample". Since sampling is irregular, this is a proxy for "Previous State".
4.  We will use the **Imputed** dataframe because lags require continuous streams (or filled gaps).
    """),
    nbf.v4.new_code_cell("""
# Creating Lags
# We will create lags for ALL features to be thorough, or just key ones?
# Let's start with Key Drivers: DO, Water_Temp, pH, Conductivity
lag_targets = ['DO', 'Water_Temp', 'pH', 'Conductivity']
# Filter to existing cols
lag_targets = [c for c in lag_targets if c in df_imputed.columns]

print(f"Generating lags for: {lag_targets}")

df_lags = df_imputed.copy()

# Sort is already done but ensuring
df_lags = df_lags.sort_values(['MonitoringLocationIdentifier', 'Date'])

for col in lag_targets:
    # Group shift
    # Lag 1
    df_lags[f'{col}_lag1'] = df_lags.groupby('MonitoringLocationIdentifier')[col].shift(1)
    # Lag 2
    df_lags[f'{col}_lag2'] = df_lags.groupby('MonitoringLocationIdentifier')[col].shift(2)

# Drop initial NaNs created by shifting
print(f"Rows before drop: {len(df_lags)}")
df_lags = df_lags.dropna()
print(f"Rows after dropping lag NaNs: {len(df_lags)}")

# Define new feature set
lag_cols = [c for c in df_lags.columns if '_lag' in c]
all_features_lagged = features + lag_cols

print(f"Feature count: {len(features)} -> {len(all_features_lagged)}")
    """),
    nbf.v4.new_code_cell("""
# 2.1 Train MLP with Lags
X_lags = df_lags[all_features_lagged]
y_lags = df_lags[target]

X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(X_lags, y_lags, test_size=0.2, random_state=RANDOM_STATE)

# Scale
scaler_l = StandardScaler()
X_tr_l_sc = scaler_l.fit_transform(X_tr_l)
X_te_l_sc = scaler_l.transform(X_te_l)

print("Training MLP (With Lags)...")
mlp_lag = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=200, random_state=RANDOM_STATE, early_stopping=True)
mlp_lag.fit(X_tr_l_sc, y_tr_l)

preds_mlp_l = mlp_lag.predict(X_te_l_sc)
print(f"MLP (Lags) R²: {r2_score(y_te_l, preds_mlp_l):.4f}")
    """),
    nbf.v4.new_code_cell("""
# 2.2 Train XGBoost with Lags
print("Training XGBoost (With Lags)...")
xgb_lag = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, n_jobs=-1, random_state=RANDOM_STATE)
xgb_lag.fit(X_tr_l, y_tr_l)

preds_xgb_l = xgb_lag.predict(X_te_l)
print(f"XGBoost (Lags) R²: {r2_score(y_te_l, preds_xgb_l):.4f}")
    """),
    nbf.v4.new_markdown_cell("""
## Experiment 3: Pure Forecasting
**Hypothesis**: In a real deployment, we won't have *today's* pH or Temperature when predicting *today's* DO (unless we have real-time sensors). A true forecast predicts $DO_t$ using only data from $t-1, t-2...$.

**Strategy**:
1.  **Target**: $DO_t$
2.  **Features**: ONLY Lagged variables ($Feature_{t-1}, Feature_{t-2}...$) + Static metadata (Lat/Lon).
3.  **Removals**: Remove all contemporaneous features ($Water\_Temp_t, pH_t$, etc.).
    """),
    nbf.v4.new_code_cell("""
# Define Forecasting Feature Set
# Keep: Lags, Time features (Year, Month - known in advance), Location
# Drop: Current measurements (Water_Temp, pH, Conductivity, etc.)

# Identify "Current" measurement columns to drop
# We assume Year, Month, DayOfYear are "known" for the target date.
time_geo_cols = ['Year', 'Month', 'DayOfYear', 'Latitude', 'Longitude', 'Season', 'Month_sin', 'Month_cos']
# Ensure they exist (from baseline preprocessing)
time_geo_cols = [c for c in time_geo_cols if c in df_lags.columns]

forecast_features = time_geo_cols + lag_cols

print("Forecasting Features (Past Only + Time/Geo):")
print(forecast_features)

X_cast = df_lags[forecast_features]
y_cast = df_lags[target]

# Retrain Split
X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(X_cast, y_cast, test_size=0.2, random_state=RANDOM_STATE)

# Scale MLP
scaler_c = StandardScaler()
X_tr_c_sc = scaler_c.fit_transform(X_tr_c)
X_te_c_sc = scaler_c.transform(X_te_c)

# 3.1 MLP Forecast
print("\\nTraining MLP Forecast Model...")
mlp_cast = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=200, early_stopping=True, random_state=RANDOM_STATE)
mlp_cast.fit(X_tr_c_sc, y_tr_c)
print(f"MLP (Forecast) R²: {r2_score(y_te_c, mlp_cast.predict(X_te_c_sc)):.4f}")

# 3.2 XGBoost Forecast
print("Training XGBoost Forecast Model...")
xgb_cast = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, n_jobs=-1, random_state=RANDOM_STATE)
xgb_cast.fit(X_tr_c, y_tr_c)
print(f"XGBoost (Forecast) R²: {r2_score(y_te_c, xgb_cast.predict(X_te_c)):.4f}")
    """),
    nbf.v4.new_code_cell("""
# Summary of Results
print("="*40)
print("TEMPORAL RESEARCH RESULTS")
print("="*40)
print(f"1. MLP (Imputed, No Lags): R² = {r2_mlp:.4f}")
print(f"2. MLP (Imputed + Lags):   R² = {r2_score(y_te_l, preds_mlp_l):.4f}")
print(f"2. XGB (Imputed + Lags):   R² = {r2_score(y_te_l, preds_xgb_l):.4f}")
print(f"3. MLP (Pure Forecast):    R² = {r2_score(y_te_c, mlp_cast.predict(X_te_c_sc)):.4f}")
print(f"3. XGB (Pure Forecast):    R² = {r2_score(y_te_c, xgb_cast.predict(X_te_c)):.4f}")
print("="*40)
    """)
]

with open('DO_prediction_RESEARCH_TEMPORAL.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook created: DO_prediction_RESEARCH_TEMPORAL.ipynb")
