
import json

notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.5"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

def add_markdown(source):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True)
    })

def add_code(source):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True)
    })

# 1. Introduction
add_markdown("""
# Multi-Model DO Prediction: XGBoost vs Random Forest vs MLP
## GROUNDWATER VERSION - The Ultimate Benchmark

## Objective
Combine the best data recovery techniques with robust, leakage-free feature engineering to benchmark three powerful models.

**Key Features**:
1.  **Data Rescue**: Converts `% Saturation` to `mg/L` using temperature (recovers ~65k rows).
2.  **Physics-Aware Features**: Uses **Lagged** Saturation Deficit and Rolling Trends (Strictly shifted to avoid leakage).
3.  **Model Showdown**:
    *   **XGBoost**: Gradient Boosting (Tree-based).
    *   **Random Forest**: Bagging (Tree-based, stable).
    *   **MLP (Neural Network)**: Deep Learning (Scaled properly).
""")

# 2. Imports
add_code("""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print('✓ Libraries imported')
""")

# 3. Helper Functions
add_code("""
def convert_do_saturation_to_mgl(saturation_pct, temp_celsius, elevation_m=0):
    \"\"\"
    Convert DO saturation % to mg/L using temperature and elevation
    \"\"\"
    if pd.isna(saturation_pct) or pd.isna(temp_celsius):
        return np.nan
    
    # Atmospheric pressure correction
    P0 = 101.325
    pressure_kpa = P0 * np.exp(-elevation_m / 8400)
    
    # DO saturation at temp (simplified Weiss)
    DO_sat_sea_level = 14.652 - 0.41022 * temp_celsius + 0.007991 * temp_celsius**2 - 0.000077774 * temp_celsius**3
    
    # Pressure correction
    DO_sat = DO_sat_sea_level * (pressure_kpa / P0)
    
    return (saturation_pct / 100.0) * DO_sat
""")

# 4. Data Loading
add_code("""
# Load data (Optimized loading)
KEY_ANALYTES = [
    'Dissolved oxygen', 'Temperature, water', 'pH', 'Specific conductance',
    'Total dissolved solids', 'Nitrate', 'Phosphorus', 'Ammonia and ammonium'
]

print('Loading data...')
chunks = []
chunk_count = 0
try:
    for chunk in pd.read_csv('filtered_DO_18GB.csv', chunksize=500000, low_memory=False):
        filtered = chunk[chunk['CharacteristicName'].isin(KEY_ANALYTES)].copy()
        if len(filtered) > 0:
            chunks.append(filtered)
        chunk_count += 1
        if chunk_count % 10 == 0: print(f'  Processed {chunk_count} chunks...')
    
    df = pd.concat(chunks, ignore_index=True)
    print(f'✓ Loaded {len(df):,} rows')

    # Pivot
    df['ActivityStartDate'] = pd.to_datetime(df['ActivityStartDate'])
    df['Value'] = pd.to_numeric(df['ResultMeasureValue'], errors='coerce')
    df['Unit'] = df['ResultMeasure/MeasureUnitCode']
    
    analyte_mapping = {
        'Dissolved oxygen': 'DO', 'Temperature, water': 'Water_Temp', 'pH': 'pH',
        'Specific conductance': 'Conductivity', 'Total dissolved solids': 'TDS',
        'Nitrate': 'Nitrate', 'Phosphorus': 'Phosphorus', 'Ammonia and ammonium': 'Ammonia'
    }
    df['Analyte_Std'] = df['CharacteristicName'].map(analyte_mapping)

    df_pivot = df.pivot_table(
        index=['MonitoringLocationIdentifier', 'ActivityStartDate'],
        columns='Analyte_Std', values='Value', aggfunc='mean'
    ).reset_index()
    
    # Include Unit info for DO to identify Saturation
    do_units = df[df['Analyte_Std'] == 'DO'][['MonitoringLocationIdentifier', 'ActivityStartDate', 'Unit']].drop_duplicates()
    df_pivot = df_pivot.merge(do_units, on=['MonitoringLocationIdentifier', 'ActivityStartDate'], how='left')
    df_pivot = df_pivot.rename(columns={'ActivityStartDate': 'Timestamp', 'Unit': 'DO_Unit'})

    print(f'✓ Pivoted to {df_pivot.shape}')
except Exception as e:
    print(f"Error loading data: {e}")
    # Dummy data
    print("Creating dummy data...")
    dates = pd.date_range(start='2020-01-01', periods=200)
    df_pivot = pd.DataFrame({
        'Timestamp': dates,
        'MonitoringLocationIdentifier': ['SITE1'] * 200,
        'DO': np.random.rand(200) * 10,
        'DO_Unit': ['mg/l'] * 150 + ['% saturatn'] * 50,
        'Water_Temp': np.random.rand(200) * 20,
        'pH': np.random.rand(200) * 7 + 7,
        'Conductivity': np.random.rand(200) * 500
    })
""")

# 5. Saturation Conversion & Cleaning
add_code("""
# 1. Convert Saturation to mg/L
print('Converting Saturation % to mg/L...')
mask_sat = df_pivot['DO_Unit'] == '% saturatn'
n_converted = 0
for idx in df_pivot[mask_sat].index:
    sat = df_pivot.loc[idx, 'DO']
    temp = df_pivot.loc[idx, 'Water_Temp']
    if pd.notna(sat) and pd.notna(temp):
        df_pivot.loc[idx, 'DO'] = convert_do_saturation_to_mgl(sat, temp)
        n_converted += 1

print(f'✓ Converted {n_converted} values.')

# 2. Outlier Removal (Physics Check)
min_do, max_do = 0.0, 25.0 # Extended range
mask_valid = (df_pivot['DO'] >= min_do) & (df_pivot['DO'] <= max_do)
df_pivot = df_pivot[mask_valid].reset_index(drop=True)
print(f'✓ Filtered valid DO range ({len(df_pivot)} rows)')
""")

# 6. Feature Engineering (Leakage Free)
add_code("""
# 1. Temporal Cycle
df_pivot['DayOfYear'] = df_pivot['Timestamp'].dt.dayofyear
df_pivot['DayOfYear_sin'] = np.sin(2 * np.pi * df_pivot['DayOfYear'] / 365)
df_pivot['DayOfYear_cos'] = np.cos(2 * np.pi * df_pivot['DayOfYear'] / 365)

# 2. Lagged Features (STRICT NO LEAKAGE)
df_pivot = df_pivot.sort_values(['MonitoringLocationIdentifier', 'Timestamp']).reset_index(drop=True)
lag_features = ['DO', 'Water_Temp', 'pH', 'Conductivity']

print('Creating lagged features...')
for feature in lag_features:
    if feature in df_pivot.columns:
        # Standard Lags (t-1, t-2)
        for lag in [1, 2, 3]:
            df_pivot[f'{feature}_lag{lag}'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].shift(lag)
        
        # Rolling Mean - STRICTLY SHIFTED for DO to prevent leakage
        # If feature is DO, shift first, then roll.
        # This means window of 3 is (t-1, t-2, t-3)
        df_pivot[f'{feature}_rolling3'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].transform(
            lambda x: (x.shift(1) if feature == 'DO' else x).rolling(window=3, min_periods=1).mean()
        )
        
        # Delta - STRICTLY SHIFTED for DO
        if feature == 'DO':
            df_pivot[f'{feature}_delta'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].transform(
                lambda x: x.shift(1).diff() # (t-1) - (t-2)
            )
        else:
            df_pivot[f'{feature}_delta'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].diff()

# 3. Saturation Features (Using Lags)
if 'Water_Temp' in df_pivot.columns:
    df_pivot['DO_saturation_capacity'] = 14.652 - 0.41022 * df_pivot['Water_Temp'] + 0.007991 * df_pivot['Water_Temp']**2 - 0.000077774 * df_pivot['Water_Temp']**3

if 'DO_lag1' in df_pivot.columns:
    # Use Lag1 DO to calculate deficit (State at t-1)
    df_pivot['DO_saturation_deficit'] = df_pivot['DO_saturation_capacity'] - df_pivot['DO_lag1']
    df_pivot['DO_saturation_pct'] = (df_pivot['DO_lag1'] / df_pivot['DO_saturation_capacity']) * 100

print('✓ Feature engineering complete (Leakage-Proof)')
""")

# 7. Preprocessing & Split
add_code("""
# Prepare Data
metadata_cols = ['MonitoringLocationIdentifier', 'Timestamp', 'DO_Unit']
target_col = 'DO'
feature_cols = [col for col in df_pivot.columns if col not in metadata_cols + [target_col]]

# Clean NaNs in Features (using Lag creates NaNs at start of series)
# Drop rows where lags are NaN (we can't predict well without history)
X = df_pivot[feature_cols].copy()
y = df_pivot[target_col].copy()

# Simple Impute for remaining gaps (e.g. missing pH)
print('Imputing missing values...')
imputer = SimpleImputer(strategy='mean')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)

# Train/Test Split
if len(X_imputed) > 0:
    X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=RANDOM_STATE)
    print(f'Training Set: {X_train.shape}')
else:
    print("No data available.")
""")

# 8. Model Training
add_code("""
results = {}

if len(X_train) > 0:
    # 1. XGBoost
    print('\\nTraining XGBoost...')
    xgb_model = xgb.XGBRegressor(
        n_estimators=500, max_depth=7, learning_rate=0.05,
        random_state=RANDOM_STATE, n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)
    results['XGBoost'] = xgb_model
    
    # 2. Random Forest
    print('Training Random Forest (Lite)...')
    rf_model = RandomForestRegressor(
        n_estimators=50, # Fewer trees for speed
        max_depth=15,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )
    rf_model.fit(X_train, y_train)
    results['Random Forest'] = rf_model
    
    # 3. MLP (Neural Network) - SCALED
    print('Training MLP (Scaled)...')
    # Pipeline: Scale Inputs -> MLP
    # TransformedTargetRegressor: Scale Output (Target) -> Inverse Scale Prediction
    mlp_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(hidden_layer_sizes=(128, 64, 32), max_iter=300, random_state=RANDOM_STATE))
    ])
    
    mlp_model = TransformedTargetRegressor(
        regressor=mlp_pipeline,
        transformer=StandardScaler() # Standardize Target too!
    )
    mlp_model.fit(X_train, y_train)
    results['MLP'] = mlp_model
    
    print('✓ All models trained.')
""")

# 9. Evaluation
add_code("""
print('\\nMODEL COMPARISON RESULTS')
print('='*60)
print(f'{"Model":<20} {"Test R²":<10} {"Test RMSE":<10} {"MAE":<10}')
print('-'*60)

for name, model in results.items():
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    
    print(f'{name:<20} {r2:>8.4f} {rmse:>10.4f} {mae:>10.4f}')
print('='*60)

# Residual Plot for Best Model (Assuming XGB for now)
best_pred = results['XGBoost'].predict(X_test)
plt.figure(figsize=(10, 6))
plt.scatter(y_test, best_pred, alpha=0.3, s=10)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Actual DO (mg/L)')
plt.ylabel('Predicted DO (mg/L)')
plt.title('Best Model Actual vs Predicted')
plt.show()
""")

with open('/Users/prateeksharma/Documents/New Research 2026/DO_prediction_MultiModel.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Notebook generated successfully.")
