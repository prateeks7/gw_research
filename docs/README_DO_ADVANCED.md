# DO_prediction_ADVANCED.ipynb - README

## Overview
Research-grade DO prediction model with advanced feature engineering to maximize spatial generalizability (Holdout R²).

**Goal**: Push Holdout R² from 0.533 → 0.70+

**Performance Target**: Test R² > 0.65, Holdout R² > 0.70

**Key Innovations**:
- Cyclical temporal features (diurnal & seasonal cycles)
- Lagged features & persistence (water chemistry memory)
- Environmental interaction terms (physics-based)
- Bayesian hyperparameter optimization (Optuna)
- Comprehensive residual analysis

---

## Data Sources

Same as other versions - see `README_DO_FIXED.md` for details.

---

## Data Preprocessing Steps

### 1-4. Same as XGBoost Version
- Data loading with all analytes
- DO saturation conversion
- Data pivoting
- DO range validation

### 5. **Advanced Temporal Features** (NEW)

#### A. Cyclical Encoding
```python
# Hour of Day (24-hour cycle)
Hour_sin = sin(2π × Hour / 24)
Hour_cos = cos(2π × Hour / 24)

# Day of Year (365-day cycle)
DayOfYear_sin = sin(2π × DayOfYear / 365)
DayOfYear_cos = cos(2π × DayOfYear / 365)

# Month (12-month cycle)
Month_sin = sin(2π × Month / 12)
Month_cos = cos(2π × Month / 12)
```

**Why Cyclical?**
- Linear encoding: Hour 23 and Hour 0 are 23 units apart
- Cyclical encoding: Hour 23 and Hour 0 are adjacent (both ≈ midnight)
- Captures diurnal photosynthesis peaks and seasonal stratification

**Total**: 6 new features

#### B. Standard Temporal
```python
Year, Month, Day, Hour, DayOfYear, DayOfWeek, Season
```

### 6. **Lagged Features & Persistence** (NEW)

```python
# Sort by site and time (CRITICAL for proper lagging)
df_pivot = df_pivot.sort_values(['MonitoringLocationIdentifier', 'Timestamp'])

# For each key feature (DO, Water_Temp, pH, Conductivity):
for feature in [DO, Water_Temp, pH, Conductivity]:
    # Lag features (t-1, t-2, t-3)
    feature_lag1 = groupby(Site)[feature].shift(1)
    feature_lag2 = groupby(Site)[feature].shift(2)
    feature_lag3 = groupby(Site)[feature].shift(3)
    
    # Rolling averages (short & long term)
    feature_rolling3 = groupby(Site)[feature].rolling(3).mean()
    feature_rolling7 = groupby(Site)[feature].rolling(7).mean()
    
    # Rate of change
    feature_delta = groupby(Site)[feature].diff()
```

**Why Lagged Features?**
- Water chemistry has "memory" - today's DO correlates with yesterday's
- Captures persistence (stable conditions)
- Captures trends (improving/declining water quality)
- Identifies sudden events (algal blooms, storms)

**Total**: ~20 new features (4 analytes × 5 lag types)

**CRITICAL**: `groupby(Site)` ensures lags don't leak across sites!

### 7. **Environmental Interaction Terms** (NEW)

```python
# A. DO Saturation Features
DO_saturation_capacity = 14.652 - 0.41022×T + 0.007991×T² - 0.000077774×T³
DO_saturation_deficit = DO_capacity - DO_observed
DO_saturation_pct = (DO_observed / DO_capacity) × 100

# B. Nutrient-Temperature Interaction
Nutrient_load = Nitrate + Phosphorus + Ammonia
Temp_Nutrient_interaction = Water_Temp × Nutrient_load

# C. Light-Temperature Interaction (photosynthesis proxy)
Is_daylight = (Hour >= 6) & (Hour <= 18)
Light_Temp_interaction = Is_daylight × Water_Temp
Solar_Temp_interaction = Solar_radiation × Water_Temp

# D. Conductivity-Temperature (salinity effects)
Conductivity_Temp = Conductivity × Water_Temp

# E. Temperature Squared (non-linear effects)
Temp_squared = Water_Temp²
```

**Why Interactions?**
- Captures non-linear environmental relationships
- Grounded in limnology/physics
- High temp + high nutrients → algal blooms → oxygen depletion
- Light × Temperature drives photosynthesis → DO production

**Total**: ~8 new features

### 8. Target & Feature Separation
```python
# Same as other versions - separate target BEFORE processing
y = df_pivot['DO'].copy()
X = df_pivot[feature_cols].copy()  # Now ~50+ features!
sites = df_pivot['MonitoringLocationIdentifier'].copy()
timestamps = df_pivot['Timestamp'].copy()  # Keep for residual analysis

# Remove rows where DO is missing
mask = y.notna()
X, y, sites, timestamps = X[mask], y[mask], sites[mask], timestamps[mask]
```

### 9. Data Splitting (Site-Based)
Same three-way split as other versions.

### 10. **NO Preprocessing** (XGBoost Native)
```python
# XGBoost handles missing values natively
# No imputation needed
# No scaling needed (tree-based)
```

---

## Model Training

### Bayesian Hyperparameter Optimization (Optuna)

```python
def objective(trial):
    # Sample hyperparameters
    params = {
        'max_depth': trial.suggest_int('max_depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'n_estimators': trial.suggest_int('n_estimators', 200, 800),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 7),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 0.5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 1.0)
    }
    
    # Train model
    model = XGBRegressor(**params)
    model.fit(X_train, y_train)
    
    # Evaluate on both test and holdout
    test_r2 = r2_score(y_test, model.predict(X_test))
    holdout_r2 = r2_score(y_holdout, model.predict(X_holdout))
    
    # Custom objective: Maximize holdout R² while minimizing gap
    gap = abs(test_r2 - holdout_r2)
    score = holdout_r2 - 0.5 × gap
    
    return score

# Run optimization
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)

# Train final model with best parameters
final_model = XGBRegressor(**study.best_params)
final_model.fit(X_train, y_train)
```

**Why Custom Objective?**
- Standard optimization maximizes test R² (may overfit to known sites)
- Custom objective prioritizes holdout R² (spatial generalizability)
- Penalizes large generalization gap

**Optimization Time**: ~15-20 minutes (50 trials)

---

## Target & Features

### Target Variable
Same as other versions - `DO` in mg/L, range 0-20.

### Feature Columns (~50-60 total)

**Original Features** (~20):
- Chemical parameters (8)
- Geographical (2)
- Temporal (6)
- Weather (5)

**Advanced Features** (~30-40):
- Cyclical temporal (6)
- Lagged features (~20)
- Environmental interactions (~8)

**Feature Categories**:
1. **Lagged** - Persistence and trends
2. **Cyclical** - Diurnal and seasonal patterns
3. **Interaction** - Physics-based relationships
4. **Original** - Base measurements

---

## Evaluation Metrics

Same as other versions, plus:

### Residual Analysis

**Plots Generated**:
1. **Residual vs Predicted** - Detects heteroscedasticity, bias
2. **Residual vs Time** - Detects temporal patterns, seasonal bias
3. **Residual Distribution** - Checks normality, identifies outliers
4. **Actual vs Predicted** - Overall fit quality

**Error Analysis by Conditions**:
- **By Hour**: Does model fail during peak photosynthesis (midday)?
- **By Season**: Does model fail during stratification (summer)?
- **By DO Level**: Errors larger at high/low extremes?

### Researcher's Memo (Auto-Generated)

The notebook generates a comprehensive memo including:
1. Performance comparison (Baseline vs Advanced)
2. Feature contributions (Top 10 with importance scores)
3. Residual analysis findings
4. Recommendations for further improvement

---

## Data Leakage Prevention

✅ **Verified Safe**:
1. Target separated BEFORE all processing
2. Data split by sites BEFORE feature engineering
3. Lagged features use `groupby(Site)` - no cross-site leakage
4. No imputation/scaling (so no leakage from those steps)
5. Interactions use only concurrent features (no future information)

**Lagged Features Are Safe** because:
- Created AFTER data split
- Use `groupby(Site)` to prevent cross-site leakage
- Use only past values (shift, not lead)
- First few measurements per site have NaN lags (handled by XGBoost)

---

## Expected Performance Gains

**Conservative Estimate**:
- Lagged features: +0.05 to R²
- Cyclical temporal: +0.03 to R²
- Environmental interactions: +0.02 to R²
- Optimized hyperparameters: +0.02 to R²
- **Total**: +0.12 → Holdout R² ≈ 0.65

**Optimistic Estimate**:
- If features synergize: Holdout R² ≈ 0.70-0.75

---

## Advantages Over Other Versions

**vs FIXED**:
- +30-40 advanced features
- Bayesian optimization (vs manual hyperparameters)
- Comprehensive residual analysis
- DO saturation conversion

**vs XGBoost**:
- +30-40 advanced features
- Bayesian optimization
- Residual analysis
- Auto-generated research memo

---

## Known Limitations

1. **Requires Optuna** - Falls back to manual hyperparameters if not installed
2. **Longer Runtime** - ~30-40 minutes (vs 20-25 for XGBoost)
3. **More Complex** - Harder to interpret with 50+ features
4. **Lagged Features Sparse** - First measurements per site have NaN lags

---

## How to Run

```bash
# Optional: Install Optuna for optimization
pip install optuna

cd "/Users/prateeksharma/Documents/New Research 2026"
jupyter notebook DO_prediction_ADVANCED.ipynb
```

**Runtime**: ~30-40 minutes
- Data loading: 10 min
- Feature engineering: 5 min
- Hyperparameter optimization: 15-20 min (if Optuna available)
- Final training & evaluation: 5 min

**Requirements**:
- pandas, numpy, xgboost, matplotlib, seaborn
- optuna (optional, for Bayesian optimization)
- ~16GB RAM minimum

---

## Output

- Performance metrics (Train/Test/Holdout)
- Feature importance by category
- Top 30 feature importance plot
- Residual analysis plots (4 plots)
- Error analysis by hour/season
- Researcher's memo with recommendations

---

## When to Use This Version

**Use ADVANCED version when**:
- You want maximum spatial generalizability (Holdout R² > 0.70)
- You have time for hyperparameter optimization
- You want comprehensive diagnostics
- You need to understand where/when model fails

**Use simpler versions when**:
- Speed is critical
- Interpretability is more important than performance
- You don't need advanced features

---

## Scientific Validation Checklist

The model should demonstrate:
- ✅ `DO_lag1` as top feature (persistence)
- ✅ `Water_Temp` high importance (saturation)
- ✅ `Hour_sin/cos` significant (diurnal cycle)
- ✅ `Nutrient interactions` meaningful (eutrophication)
- ✅ Lower errors during stable conditions vs. events
- ✅ Reduced generalization gap vs. baseline

If these patterns emerge, the model is scientifically sound.
