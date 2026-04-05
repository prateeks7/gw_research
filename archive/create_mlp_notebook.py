
import nbformat as nbf

nb = nbf.v4.new_notebook()

# 1. Introduction
nb.cells.append(nbf.v4.new_markdown_cell("""
# DO Prediction using Multi-Layer Perceptron (Neural Network)
## GROUNDWATER VERSION - MLP

## Objective
Train a Neural Network (MLP) to predict Dissolved Oxygen (DO) levels, aiming to outperform the XGBoost baseline.

**Key Improvements for NN**:
1.  **Feature Scaling**: Neural Networks require scaled data (mean=0, std=1) for calculating gradients effectively.
2.  **Architecture**: 3-Layer Deep Network (128 -> 64 -> 32 neurons) with ReLU activation.
3.  **Leakage-Free Features**: Incorporating the strict lag-based checks from the verified fix.
"""))

# 2. Imports
nb.cells.append(nbf.v4.new_code_cell("""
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
"""))

# 3. Load Data
nb.cells.append(nbf.v4.new_code_cell("""
# Load data (Optimized loading)
KEY_ANALYTES = [
    'Dissolved oxygen', 'Temperature, water', 'pH', 'Specific conductance',
    'Total dissolved solids', 'Nitrate', 'Phosphorus', 'Ammonia and ammonium'
]

print('Loading data...')
chunks = []
chunk_count = 0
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
"""))

# 4. Feature Engineering (LEAKAGE FREE)
nb.cells.append(nbf.v4.new_code_cell("""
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
    df_pivot['DO_saturation_deficit'] = df_pivot['DO_saturation_capacity'] - df_pivot['DO_lag1']
    df_pivot['DO_saturation_pct'] = (df_pivot['DO_lag1'] / df_pivot['DO_saturation_capacity']) * 100

print('✓ Feature engineering complete (Leakage-Proof)')
"""))

# 5. Preprocessing for NN
nb.cells.append(nbf.v4.new_code_cell("""
# Prepare Data
metadata_cols = ['MonitoringLocationIdentifier', 'Timestamp']
target_col = 'DO'
feature_cols = [col for col in df_pivot.columns if col not in metadata_cols + [target_col]]

# Remove missing targets
mask = df_pivot[target_col].notna()
X = df_pivot.loc[mask, feature_cols].copy()
y = df_pivot.loc[mask, target_col].copy()

# CLEANING: NNs crash on NaN. We must impute.
print('Imputing missing values...')
imputer = SimpleImputer(strategy='mean')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)

# SCALING: Critical for NNs (Mean=0, Std=1)
print('Scaling features...')
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=feature_cols)

print(f'Data prepared: {X_scaled.shape}')
"""))

# 6. Training MLP
nb.cells.append(nbf.v4.new_code_cell("""
# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=RANDOM_STATE)

print('Training MLP Regressor (Neural Network)...')
print('Architecture: Input -> 128 -> 64 -> 32 -> Output')
print('This might take a few minutes...')

mlp = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    alpha=0.0001, # L2 regularization
    batch_size='auto',
    learning_rate='adaptive',
    max_iter=500,
    early_stopping=True, # Stop if validation score doesn't improve
    validation_fraction=0.1,
    random_state=RANDOM_STATE,
    verbose=True
)

mlp.fit(X_train, y_train)
print('✓ Training complete')
"""))

# 7. Evaluation
nb.cells.append(nbf.v4.new_code_cell("""
# Evaluate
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
plt.plot([0, 20], [0, 20], 'r--')
plt.xlabel('Actual DO')
plt.ylabel('Predicted DO')
plt.title('MLP: Actual vs Predicted')
plt.show()
"""))

with open('/Users/prateeksharma/Documents/New Research 2026/DO_prediction_MLP.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook generated successfully.")
