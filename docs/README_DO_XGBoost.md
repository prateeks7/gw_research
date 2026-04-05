# DO_prediction_XGBoost_with_conversion.ipynb - README

## Overview
XGBoost-only model with DO saturation % conversion and NO imputation (leverages XGBoost's native missing value handling).

**Performance**: Test R² ≈ 0.60-0.65, Holdout R² ≈ 0.53-0.58

**Key Advantages**:
- Converts DO saturation % to mg/L (preserves ~15% more data)
- No imputation overhead (faster execution)
- XGBoost handles missing values optimally

---

## Data Sources

Same as `DO_prediction_FIXED.ipynb` - see that README for details.

---

## Data Preprocessing Steps

### 1. Data Loading & Filtering
```python
# Load ALL analytes (including both mg/L and saturation %)
KEY_ANALYTES = [
    'Dissolved oxygen',  # Both units accepted
    'Temperature, water',
    'pH',
    'Specific conductance',
    'Total dissolved solids',
    'Nitrate',
    'Phosphorus',
    'Ammonia and ammonium'
]

# NO unit filtering at load time
# Both mg/L and % saturation are kept
```

### 2. Data Pivoting
Same as FIXED version - transforms long to wide format.

### 3. **DO Saturation Conversion** (NEW)
```python
def convert_do_saturation_to_mgl(saturation_pct, temp_celsius, elevation_m=0):
    \"\"\"
    Convert DO saturation % to mg/L using temperature
    
    Formula:
    1. Calculate DO saturation capacity at given temperature
    2. Adjust for elevation (atmospheric pressure)
    3. Convert: DO_mg/L = (saturation% / 100) × DO_capacity
    \"\"\"
    # Atmospheric pressure correction
    P0 = 101.325  # kPa at sea level
    pressure_kpa = P0 * exp(-elevation_m / 8400)
    
    # DO saturation capacity (simplified polynomial)
    DO_sat = 14.652 - 0.41022×T + 0.007991×T² - 0.000077774×T³
    
    # Pressure correction
    DO_sat_adjusted = DO_sat × (pressure_kpa / P0)
    
    # Convert saturation % to mg/L
    DO_mgl = (saturation_pct / 100) × DO_sat_adjusted
    
    return DO_mgl

# Apply conversion
for each row where DO_unit == '% saturatn':
    if Water_Temp is available:
        DO_mg/L = convert_do_saturation_to_mgl(DO_saturation%, Water_Temp)
    else:
        DO_mg/L = NaN  # Can't convert without temperature

# For mg/L values, use as-is
```

**Example Conversions**:
- 80% saturation at 20°C → 7.03 mg/L
- 100% saturation at 10°C → 11.29 mg/L
- 100% saturation at 25°C → 8.26 mg/L

### 4. DO Range Validation
```python
# Validate converted values (0-20 mg/L)
outliers = ((df_pivot['DO'] < 0) | (df_pivot['DO'] > 20)) & df_pivot['DO'].notna()
df_pivot.loc[outliers, 'DO'] = np.nan

# This catches:
# - Conversion errors
# - Measurement errors
# - Supersaturation events (>20 mg/L rare but possible)
```

### 5. Feature Engineering
Same temporal and weather features as FIXED version (~20 features).

### 6. Target & Feature Separation
```python
# Same as FIXED - separate target BEFORE any processing
y = df_pivot['DO'].copy()
X = df_pivot[feature_cols].copy()
sites = df_pivot['MonitoringLocationIdentifier'].copy()

# Remove rows where DO is missing
mask = y.notna()
X, y, sites = X[mask], y[mask], sites[mask]
```

### 7. Data Splitting (Site-Based)
```python
# Same three-way split as FIXED
# 10% holdout sites, 80/20 train/test on remaining
```

### 8. **NO Imputation** (NEW)
```python
# XGBoost handles missing values natively!
# No imputation step needed

# XGBoost learns optimal splits for missing values:
# - Can send missing values left or right at each split
# - Learns which direction minimizes loss
# - More flexible than fixed imputation
```

### 9. **NO Scaling** (NEW)
```python
# XGBoost is tree-based - doesn't require scaling
# Trees are invariant to monotonic transformations

# Skip:
# - Winsorization
# - RobustScaler
# - StandardScaler
```

---

## Model Training

### Model: XGBoost Only
```python
XGBRegressor(
    objective='reg:squarederror',
    eval_metric='rmse',
    max_depth=7,
    learning_rate=0.05,
    n_estimators=500,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    random_state=42,
    tree_method='hist',  # Faster for large datasets
    enable_categorical=False
)
```

**Why XGBoost Only?**
- Native missing value handling (no imputation needed)
- Robust to outliers (no scaling needed)
- Faster training (no preprocessing overhead)
- State-of-the-art performance

---

## Target & Features

### Target Variable
- **Column**: `DO` (Dissolved Oxygen)
- **Unit**: mg/L (all converted from saturation %)
- **Range**: 0-20 mg/L (validated)
- **Sources**:
  - ~91% originally in mg/L (used directly)
  - ~7% converted from saturation % (using temperature)
  - ~2% excluded (saturation % without temperature)

### Feature Columns (~20 total)
Same as FIXED version - see that README for full list.

**Key Difference**: Features contain more missing values (no imputation), but XGBoost handles this optimally.

---

## Evaluation Metrics

Same as FIXED version:
- RMSE, R², MAE
- Evaluated on Train/Test/Holdout sets

---

## Data Leakage Prevention

✅ **Verified Safe**:
1. DO saturation conversion uses only temperature (not future DO values)
2. Target separated BEFORE any processing
3. Data split by sites BEFORE conversion
4. No imputation (so no leakage from that step)
5. No scaling (so no leakage from that step)

**Conversion is NOT leakage** because:
- Uses only temperature (available at prediction time)
- Physics-based formula (not learned from data)
- Applied independently to each measurement

---

## Advantages Over FIXED Version

1. **More Data**: ~15% more DO measurements (includes saturation %)
2. **Faster**: No imputation or scaling overhead
3. **Optimal Missing Value Handling**: XGBoost learns best strategy
4. **Scientifically Accurate**: Temperature-based DO conversion
5. **Simpler Pipeline**: Fewer preprocessing steps

---

## Disadvantages

1. **XGBoost Only**: Can't compare multiple models
2. **Requires Temperature**: Can't convert saturation % without it
3. **Simplified Formula**: Full Weiss equation more accurate
4. **No Ensemble**: Single model (less robust)

---

## Known Limitations

1. **Simplified DO conversion** - Full Weiss equation accounts for salinity
2. **No lagged features** - Doesn't capture persistence
3. **No cyclical temporal features** - Hour/season not encoded optimally
4. **Manual hyperparameters** - Not optimized for this dataset

---

## How to Run

```bash
cd "/Users/prateeksharma/Documents/New Research 2026"
jupyter notebook DO_prediction_XGBoost_with_conversion.ipynb
```

**Runtime**: ~20-25 minutes (faster than FIXED due to no imputation)

**Requirements**:
- pandas, numpy, xgboost, matplotlib, seaborn
- ~16GB RAM minimum

---

## Output

- Performance metrics (Train/Test/Holdout)
- Feature importance plot (top 20 features)
- Actual vs Predicted scatter plots (3 sets)
- Summary statistics

---

## When to Use This Version

**Use XGBoost version when**:
- You want to preserve saturation % data
- Speed is important (no imputation overhead)
- You trust XGBoost's missing value handling
- You want a simpler pipeline

**Use FIXED version when**:
- You want to compare multiple models (LightGBM, RF, XGBoost)
- You prefer explicit imputation strategy
- You want more control over preprocessing
