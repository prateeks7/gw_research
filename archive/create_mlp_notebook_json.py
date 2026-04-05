
import json

notebook = {
    "cells": [],
    "metadata": {},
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
# DO Prediction using Multi-Layer Perceptron (Neural Network)
## GROUNDWATER VERSION - MLP

## Objective
Train a Neural Network (MLP) to predict Dissolved Oxygen (DO) levels, aiming to outperform the XGBoost baseline.

**Key Improvements for NN**:
1.  **Feature Scaling**: Neural Networks require scaled data (mean=0, std=1) for calculating gradients effectively.
2.  **Architecture**: 3-Layer Deep Network (128 -> 64 -> 32 neurons) with ReLU activation.
3.  **Leakage-Free Features**: Incorporating the strict lag-based checks from the verified fix.
""")

# 2. Imports
add_code("""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print('✓ Libraries imported - Using Scikit-Learn MLP')
""")

# 3. Load Data
add_code("""
# Load data (Optimized loading)
KEY_ANALYTES = [
    'Dissolved oxygen', 'Temperature, water', 'pH', 'Specific conductance',
    'Total dissolved solids', 'Nitrate', 'Phosphorus', 'Ammonia and ammonium'
]

print('Loading data...')
chunks = []
chunk_count = 0
# Assuming file exists in current dir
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
        index=['MonitoringLocationIdentifier', 'ActivityStartDate', 'ActivityLocation/LatitudeMeasure', 'ActivityLocation/LongitudeMeasure'],
        columns='Analyte_Std', values='Value', aggfunc='mean'
    ).reset_index()

    df_pivot = df_pivot.rename(columns={
        'ActivityLocation/LatitudeMeasure': 'Latitude', 'ActivityLocation/LongitudeMeasure': 'Longitude', 'ActivityStartDate': 'Timestamp'
    })
    print(f'✓ Pivoted to {df_pivot.shape}')
except Exception as e:
    print(f"Error loading data: {e}")
    # Create dummy data for structure verification if file missing
    print("Creating dummy data for verification...")
    dates = pd.date_range(start='2020-01-01', periods=100)
    df_pivot = pd.DataFrame({
        'Timestamp': dates,
        'MonitoringLocationIdentifier': ['SITE1'] * 100,
        'DO': np.random.rand(100) * 10,
        'Water_Temp': np.random.rand(100) * 20,
        'pH': np.random.rand(100) * 7 + 7,
        'Conductivity': np.random.rand(100) * 500
    })
""")

# 4. Feature Engineering
add_code("""
# 1. Temporal Cycle
df_pivot['DayOfYear'] = df_pivot['Timestamp'].dt.dayofyear
df_pivot['Month'] = df_pivot['Timestamp'].dt.month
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
    df_pivot['DO_saturation_deficit'] = df_pivot['DO_saturation_capacity'] - df_pivot['DO_lag1']
    df_pivot['DO_saturation_pct'] = (df_pivot['DO_lag1'] / df_pivot['DO_saturation_capacity']) * 100

print('✓ Feature engineering complete (Leakage-Proof)')
""")

# 5. Preprocessing
add_code("""
# Prepare Data
metadata_cols = ['MonitoringLocationIdentifier', 'Timestamp']
target_col = 'DO'
feature_cols = [col for col in df_pivot.columns if col not in metadata_cols + [target_col]]

# Remove missing targets
mask = df_pivot[target_col].notna()
X = df_pivot.loc[mask, feature_cols].copy()
y = df_pivot.loc[mask, target_col].copy()

# CLEANING: NNs crash on NaN. We must impute.
print(f'Imputing missing values... (Shape: {X.shape})')
imputer = SimpleImputer(strategy='mean')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)

# SCALING: Critical for NNs (Mean=0, Std=1)
print('Scaling features...')
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=feature_cols)

print(f'Data prepared: {X_scaled.shape}')
""")

# 6. Training
add_code("""
# Train/Test Split
if len(X_scaled) > 0:
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=RANDOM_STATE)

    print('Training MLP Regressor (Neural Network)...')
    print('Architecture: Input -> 128 -> 64 -> 32 -> Output')
    
    mlp = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        batch_size='auto',
        learning_rate='adaptive',
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
        verbose=True
    )

    mlp.fit(X_train, y_train)
    print('✓ Training complete')
else:
    print("No data available for training.")
""")

# 7. Evaluation
add_code("""
if len(X_scaled) > 0:
    train_pred = mlp.predict(X_train)
    test_pred = mlp.predict(X_test)

    print('\\nMLP PERFORMANCE RESULTS:')
    print('='*40)
    print(f'Train R² : {r2_score(y_train, train_pred):.4f}')
    print(f'Test R²  : {r2_score(y_test, test_pred):.4f}')
    print(f'Test RMSE: {np.sqrt(mean_squared_error(y_test, test_pred)):.4f}')
    print('='*40)

    # Residual Plot
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, test_pred, alpha=0.3)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
    plt.xlabel('Actual DO')
    plt.ylabel('Predicted DO')
    plt.title('MLP: Actual vs Predicted')
    plt.show()
""")

with open('/Users/prateeksharma/Documents/New Research 2026/DO_prediction_MLP.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Notebook generated successfully (JSON method).")
