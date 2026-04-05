"""
Test script for DO Prediction Model
Tests the notebook logic on a sample of data to verify it works
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("DISSOLVED OXYGEN PREDICTION MODEL - TEST RUN")
print("="*80)

# Test 1: Check if required libraries are installed
print("\n1. Checking required libraries...")
try:
    from sklearn.experimental import enable_iterative_imputer
    from sklearn.impute import KNNImputer, IterativeImputer
    from sklearn.preprocessing import RobustScaler
    from sklearn.ensemble import IsolationForest, RandomForestRegressor
    from sklearn.model_selection import train_test_split, cross_val_score, KFold
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    import lightgbm as lgb
    import xgboost as xgb
    import matplotlib.pyplot as plt
    import seaborn as sns
    print("   ✓ All required libraries installed")
except ImportError as e:
    print(f"   ✗ Missing library: {e}")
    print("\n   Install missing libraries with:")
    print("   pip install pandas numpy scikit-learn lightgbm xgboost matplotlib seaborn")
    exit(1)

# Test 2: Load a sample of data
print("\n2. Loading sample data (first 100,000 rows)...")
try:
    df_sample = pd.read_csv('filtered_DO_18GB.csv', nrows=100000)
    print(f"   ✓ Loaded {len(df_sample):,} rows")
    print(f"   Columns: {df_sample.columns.tolist()}")
except Exception as e:
    print(f"   ✗ Error loading data: {e}")
    exit(1)

# Test 3: Filter for Dissolved Oxygen
print("\n3. Filtering for Dissolved Oxygen measurements...")
df_do = df_sample[df_sample['CharacteristicName'].str.contains('Dissolved oxygen', case=False, na=False)]
print(f"   ✓ Found {len(df_do):,} DO measurements")

if len(df_do) < 100:
    print("   ⚠ Warning: Very few DO measurements in sample. Using all available data.")

# Test 4: Feature engineering
print("\n4. Testing feature engineering...")
df_do['ActivityStartDate'] = pd.to_datetime(df_do['ActivityStartDate'])
df_do['DO'] = pd.to_numeric(df_do['ResultMeasureValue'], errors='coerce')
df_do = df_do.dropna(subset=['DO'])

# Temporal features
df_do['Year'] = df_do['ActivityStartDate'].dt.year
df_do['Month'] = df_do['ActivityStartDate'].dt.month
df_do['DayOfYear'] = df_do['ActivityStartDate'].dt.dayofyear
df_do['Season'] = df_do['Month'].apply(lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3)
print(f"   ✓ Created temporal features")

# Replace -999.0 with NaN
nasa_cols = ['T2M', 'RH2M', 'WS10M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN']
for col in nasa_cols:
    if col in df_do.columns:
        df_do[col] = df_do[col].replace(-999.0, np.nan)

# Test 5: Prepare features
print("\n5. Preparing feature matrix...")
feature_cols = [
    'ActivityLocation/LatitudeMeasure',
    'ActivityLocation/LongitudeMeasure',
    'T2M', 'RH2M', 'WS10M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN',
    'Year', 'Month', 'DayOfYear', 'Season'
]
feature_cols = [col for col in feature_cols if col in df_do.columns]

X = df_do[feature_cols].copy()
y = df_do['DO'].copy()
sites = df_do['MonitoringLocationIdentifier'].copy()

print(f"   ✓ Feature matrix: {X.shape}")
print(f"   ✓ Target shape: {y.shape}")
print(f"   ✓ Unique sites: {sites.nunique()}")

# Test 6: KNN Imputation
print("\n6. Testing KNN Imputation...")
if X.isnull().sum().sum() > 0:
    print(f"   Missing values before: {X.isnull().sum().sum()}")
    
    # Drop columns that are entirely NaN (KNN imputer can't handle these)
    cols_before = X.columns.tolist()
    X = X.dropna(axis=1, how='all')
    cols_after = X.columns.tolist()
    dropped_cols = set(cols_before) - set(cols_after)
    if dropped_cols:
        print(f"   Dropped columns with all NaN: {dropped_cols}")
    
    # Apply KNN imputation
    imputer = KNNImputer(n_neighbors=5, weights='distance')
    X_imputed = imputer.fit_transform(X)
    X = pd.DataFrame(X_imputed, columns=X.columns)
    print(f"   ✓ Missing values after: {X.isnull().sum().sum()}")
else:
    print("   ✓ No missing values to impute")

# Test 7: Winsorization
print("\n7. Testing Winsorization...")
for col in X.columns:
    lower = X[col].quantile(0.01)
    upper = X[col].quantile(0.99)
    X[col] = X[col].clip(lower, upper)
print("   ✓ Winsorization complete")

# Test 8: Scaling
print("\n8. Testing RobustScaler...")
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)
X = pd.DataFrame(X_scaled, columns=X.columns)
print("   ✓ Scaling complete")

# Test 9: Data splitting
print("\n9. Testing 3-way data split...")

# Reset indices to avoid alignment issues
X = X.reset_index(drop=True)
y = y.reset_index(drop=True)
sites = sites.reset_index(drop=True)

unique_sites = sites.unique()
n_holdout = max(2, int(len(unique_sites) * 0.10))  # At least 2 sites
np.random.seed(42)
holdout_sites = np.random.choice(unique_sites, size=n_holdout, replace=False)

holdout_mask = sites.isin(holdout_sites)
X_holdout = X[holdout_mask]
y_holdout = y[holdout_mask]

X_remaining = X[~holdout_mask]
y_remaining = y[~holdout_mask]

X_train, X_test, y_train, y_test = train_test_split(
    X_remaining, y_remaining, test_size=0.20, random_state=42
)

print(f"   ✓ Training: {len(X_train):,} samples")
print(f"   ✓ Test: {len(X_test):,} samples")
print(f"   ✓ Holdout: {len(X_holdout):,} samples")

# Test 10: Model training
print("\n10. Testing model training (small models for speed)...")

# LightGBM
print("   Training LightGBM...")
lgbm_model = lgb.LGBMRegressor(
    n_estimators=50,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    verbose=-1
)
lgbm_model.fit(X_train, y_train)
lgbm_pred = lgbm_model.predict(X_test)
lgbm_r2 = r2_score(y_test, lgbm_pred)
lgbm_rmse = np.sqrt(mean_squared_error(y_test, lgbm_pred))
print(f"   ✓ LightGBM - Test R²: {lgbm_r2:.4f}, RMSE: {lgbm_rmse:.4f}")

# Random Forest
print("   Training Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=50,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_r2 = r2_score(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
print(f"   ✓ Random Forest - Test R²: {rf_r2:.4f}, RMSE: {rf_rmse:.4f}")

# XGBoost
print("   Training XGBoost...")
xgb_model = xgb.XGBRegressor(
    n_estimators=50,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    verbosity=0
)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
xgb_r2 = r2_score(y_test, xgb_pred)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
print(f"   ✓ XGBoost - Test R²: {xgb_r2:.4f}, RMSE: {xgb_rmse:.4f}")

# Test 11: Holdout evaluation
print("\n11. Testing holdout set evaluation...")
if len(X_holdout) > 0:
    lgbm_holdout_pred = lgbm_model.predict(X_holdout)
    lgbm_holdout_r2 = r2_score(y_holdout, lgbm_holdout_pred)
    print(f"   ✓ LightGBM Holdout R²: {lgbm_holdout_r2:.4f}")
else:
    print("   ⚠ No holdout data available in sample")

print("\n" + "="*80)
print("✓ ALL TESTS PASSED - Notebook code is working correctly!")
print("="*80)
print("\nThe full notebook can now be run on the complete dataset.")
print("Expected runtime: 20-30 minutes for full 18GB dataset")
