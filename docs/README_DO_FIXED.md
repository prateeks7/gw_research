# DO_prediction_FIXED.ipynb - README

## Overview
Basic multi-analyte DO prediction model with proper unit filtering and data quality validation.

**Performance**: Test R² ≈ 0.60-0.65, Holdout R² ≈ 0.50-0.55

---

## Data Sources

### Input File
- **File**: `filtered_DO_18GB.csv` (18GB, ~26.8 million rows)
- **Format**: Long format (one row per measurement)
- **Key Columns**:
  - `MonitoringLocationIdentifier` - Site ID
  - `ActivityStartDate` - Measurement timestamp
  - `CharacteristicName` - Analyte name (e.g., "Dissolved oxygen", "pH")
  - `ResultMeasureValue` - Measurement value
  - `ResultMeasure/MeasureUnitCode` - Unit (e.g., "mg/l", "% saturatn")
  - `ActivityLocation/LatitudeMeasure` - Latitude
  - `ActivityLocation/LongitudeMeasure` - Longitude
  - NASA POWER weather columns: `T2M`, `RH2M`, `WS10M`, `PRECTOTCORR`, `ALLSKY_SFC_SW_DWN`

---

## Data Preprocessing Steps

### 1. Data Loading & Filtering
```python
# Load only key analytes (reduces memory)
KEY_ANALYTES = [
    'Dissolved oxygen',          # Target
    'Temperature, water',        # 68% coverage
    'pH',                        # 66% coverage
    'Specific conductance',      # 96% coverage
    'Total dissolved solids',    # 47% coverage
    'Nitrate',                   # 29% coverage
    'Phosphorus',                # 12% coverage
    'Ammonia and ammonium'       # Eutrophication indicator
]

# Filter for ONLY mg/L unit (exclude saturation %)
do_mask = filtered['CharacteristicName'] == 'Dissolved oxygen'
filtered.loc[do_mask & (filtered['ResultMeasure/MeasureUnitCode'] != 'mg/l'), 
             'ResultMeasureValue'] = np.nan
```

### 2. Data Pivoting
```python
# Transform from long to wide format
# Before: Site | Date | Analyte | Value
# After:  Site | Date | DO | pH | Nitrate | Temp | ...

df_pivot = df.pivot_table(
    index=['MonitoringLocationIdentifier', 'ActivityStartDate', 'Latitude', 'Longitude'],
    columns='Analyte_Std',
    values='Value',
    aggfunc='mean'  # Average if multiple measurements same day
)
```

### 3. DO Range Validation
```python
# Remove outliers (0-20 mg/L is reasonable for freshwater)
do_mask = (df_pivot['DO'] >= 0) & (df_pivot['DO'] <= 20)
df_pivot.loc[~do_mask, 'DO'] = np.nan

# Typical DO ranges:
# - 0-5 mg/L: Hypoxic (stressed)
# - 5-8 mg/L: Moderate
# - 8-12 mg/L: Good
# - >12 mg/L: Supersaturated (photosynthesis)
```

### 4. Feature Engineering
```python
# Temporal features
Year, Month, DayOfYear, Quarter, Season
Month_sin, Month_cos  # Cyclical encoding

# Weather features (NASA POWER)
T2M, RH2M, WS10M, PRECTOTCORR, ALLSKY_SFC_SW_DWN
# Replace -999.0 with NaN

# Total features: ~20
```

### 5. Target & Feature Separation (NO LEAKAGE)
```python
# CRITICAL: Separate target BEFORE any preprocessing
y = df_pivot['DO'].copy()
X = df_pivot[feature_cols].copy()  # Excludes 'DO'
sites = df_pivot['MonitoringLocationIdentifier'].copy()

# Remove rows where DO is missing (can't train without target)
mask = y.notna()
X = X[mask].reset_index(drop=True)
y = y[mask].reset_index(drop=True)
sites = sites[mask].reset_index(drop=True)
```

### 6. Data Splitting (Site-Based, BEFORE Preprocessing)
```python
# Three-way split by SITES (not random rows)
# This tests spatial generalizability

# 1. Holdout sites (10% of sites) - Never seen during training
holdout_sites = random.choice(unique_sites, size=10%)
X_holdout = X[sites.isin(holdout_sites)]
y_holdout = y[sites.isin(holdout_sites)]

# 2. Train/Test split on remaining sites (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_remaining, y_remaining, test_size=0.20
)

# Verify NO site overlap
assert len(train_sites ∩ test_sites) == 0
assert len(train_sites ∩ holdout_sites) == 0
assert len(test_sites ∩ holdout_sites) == 0
```

### 7. Imputation (Fit on Train Only)
```python
# Drop all-NaN columns first (prevents dimension mismatch)
cols_to_keep = X_train.columns[~X_train.isna().all()]
X_train = X_train[cols_to_keep]
X_test = X_test[cols_to_keep]
X_holdout = X_holdout[cols_to_keep]

# KNN Imputation (k=5, distance-weighted)
imputer = KNNImputer(n_neighbors=5, weights='distance')
X_train = imputer.fit_transform(X_train)  # Fit on train only
X_test = imputer.transform(X_test)        # Transform test
X_holdout = imputer.transform(X_holdout)  # Transform holdout
```

### 8. Winsorization & Scaling (Fit on Train Only)
```python
# Winsorization (cap at 1st and 99th percentiles from TRAIN)
lower_bounds = X_train.quantile(0.01)
upper_bounds = X_train.quantile(0.99)
X_train = X_train.clip(lower_bounds, upper_bounds)
X_test = X_test.clip(lower_bounds, upper_bounds)
X_holdout = X_holdout.clip(lower_bounds, upper_bounds)

# RobustScaler (resistant to outliers)
scaler = RobustScaler()
X_train = scaler.fit_transform(X_train)  # Fit on train only
X_test = scaler.transform(X_test)
X_holdout = scaler.transform(X_holdout)
```

---

## Model Training

### Models Trained
1. **LightGBM** - Fast, handles missing data well
2. **Random Forest** - Robust baseline
3. **XGBoost** - Industry standard

### Hyperparameters (Default/Manual)
```python
LightGBM:
  num_leaves: 50
  learning_rate: 0.05
  n_estimators: 500
  max_depth: 10

Random Forest:
  n_estimators: 200
  max_depth: 20
  min_samples_split: 5

XGBoost:
  max_depth: 7
  learning_rate: 0.05
  n_estimators: 500
```

---

## Target & Features

### Target Variable
- **Column**: `DO` (Dissolved Oxygen)
- **Unit**: mg/L (milligrams per liter)
- **Range**: 0-20 mg/L (validated)
- **Distribution**: Right-skewed (median ~3-5 mg/L, mean ~5-7 mg/L)

### Feature Columns (~20 total)

**Chemical Parameters** (8):
- `Water_Temp` - Water temperature (°C)
- `pH` - Acidity/alkalinity
- `Conductivity` - Specific conductance (μS/cm)
- `TDS` - Total dissolved solids (mg/L)
- `Nitrate` - Nitrate concentration (mg/L)
- `Phosphorus` - Phosphorus concentration (mg/L)
- `Ammonia` - Ammonia and ammonium (mg/L)
- `Elevation` - Elevation above sea level (m)

**Geographical** (2):
- `Latitude` - Site latitude
- `Longitude` - Site longitude

**Temporal** (6):
- `Year`, `Month`, `DayOfYear`, `Quarter`, `Season`
- `Month_sin`, `Month_cos` - Cyclical month encoding

**Weather (NASA POWER)** (5):
- `T2M` - Air temperature (°C)
- `RH2M` - Relative humidity (%)
- `WS10M` - Wind speed at 10m (m/s)
- `PRECTOTCORR` - Precipitation (mm/day)
- `ALLSKY_SFC_SW_DWN` - Solar radiation (kW-hr/m²/day)

---

## Evaluation Metrics

### Metrics Used
- **RMSE** (Root Mean Squared Error) - mg/L, lower is better
- **R²** (Coefficient of Determination) - 0 to 1, higher is better
- **MAE** (Mean Absolute Error) - mg/L, lower is better

### Evaluation Sets
1. **Training Set** - Check for overfitting (should have high R²)
2. **Test Set** - Performance on known sites
3. **Holdout Set** - **Critical** - Spatial generalizability to NEW sites

### Success Criteria
- Holdout R² > 0.5 (acceptable spatial generalization)
- RMSE < 2.0 mg/L (acceptable for water quality)
- Test R² - Holdout R² < 0.1 (small generalization gap)

---

## Data Leakage Prevention

✅ **Verified Safe**:
1. Target (`DO`) separated BEFORE any preprocessing
2. Data split by sites BEFORE imputation/scaling
3. Imputer/scaler fit on training data only
4. No site overlap between train/test/holdout
5. DO unit filtered to mg/L only (no mixing with saturation %)

---

## Known Limitations

1. **Sparse data after pivoting** - Only ~5-10% of rows have DO measurements
2. **No saturation conversion** - Excludes ~7% of DO measurements in % saturation
3. **Limited temporal features** - No hour-of-day (if available in data)
4. **No lagged features** - Doesn't capture persistence/trends
5. **Manual hyperparameters** - Not optimized for this specific dataset

---

## How to Run

```bash
cd "/Users/prateeksharma/Documents/New Research 2026"
jupyter notebook DO_prediction_FIXED.ipynb
```

**Runtime**: ~25-30 minutes for full 18GB dataset

**Requirements**:
- pandas, numpy, scikit-learn, lightgbm, xgboost, matplotlib, seaborn
- ~16GB RAM minimum

---

## Output

- Performance metrics table (Train/Test/Holdout)
- Feature importance plots (top 15 features)
- Actual vs Predicted scatter plots
- Model comparison summary
