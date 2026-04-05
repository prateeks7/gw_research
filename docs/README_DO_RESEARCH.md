# DO_prediction_RESEARCH.ipynb - README
## "The Hydro-Geologic Ensemble"

## Overview
**State-of-the-art groundwater DO prediction model**.
Designed specifically for aquifer systems, moving beyond simple "water quality" metrics to incorporate hydrogeological depth, recharge dynamics, and spatial autocorrelation.

**Target**: Holdout R² > 0.65 (Significant improvement over ~0.53 baseline)

---

## 🔬 Scientific Enhancements

### 1. Vertical Domain: Depth Normalization
- **Feature**: `Depth_To_Water` (Distance from surface to water table).
- **Physics**: Deeper water = Older, longer residence time = Lower DO (usually).
- **Innovation**: Automatically parses mixed units ('ft', 'feet', 'm') and normalizes strictly to **meters**.

### 2. Horizontal Domain: Spatial KNN
- **Feature**: `Nearest_Neighbor_Mean_DO`
- **Physics**: Aquifers are spatially continuous. If a well 500m away has low DO, this well likely does too.
- **Implementation**: Uses `cKDTree` to find $k=5$ nearest neighbors. Validates purely on training data to prevent leakage.

### 3. Temporal Domain: Recharge Lags
- **Features**: `Precip_30d_sum`, `Precip_90d_sum`.
- **Physics**: Rain today doesn't affect groundwater today. It takes weeks/months to infiltrate. This feature captures "fresh" oxygenated recharge pulses.

### 4. Model Architecture: Stacking Ensemble
- **Base Learners**:
    - **XGBoost**: The reliable standard.
    - **LightGBM**: Fast, handles large data well.
    - **CatBoost**: Excellent with categorical data and robust to noise.
- **Meta Learner**: **Ridge Regression**.
- **Why?**: Ensembling reduces individual model bias and variance, typically yielding a +0.03-0.05 R² boost.

---

## 🛠 Data Pipeline

1.  **Extract**: Loads big data (`filtered_DO_18GB.csv`).
2.  **Filter**: Keeps standard analytes + **Depth**.
3.  **Normalize**: Converts all depth units to meters.
4.  **Weather Merge**: Joins NASA POWER data (Temp, Precip).
5.  **Engineer**:
    - Calculates 30d/90d weather rolling sums.
    - Calculates `Recharge_Potential` (Precip / Depth).
    - Creates `Geo_Signature` (Conductivity * pH).
6.  **Validate**: Strict `0 <= DO <= 12` mg/L range (Groundwater standard).
7.  **Spatial Split**: K-Means clustering on Lat/Lon. Holdout set is an entire *spatial cluster* (harder/truer test than random shuffle).

---

## 🚀 How to Run

```bash
cd "/Users/prateeksharma/Documents/New Research 2026"
jupyter notebook DO_prediction_RESEARCH.ipynb
```

**Runtime**: ~45-60 minutes (Stacking Ensemble helps accuracy but costs compute).
**Memory**: ~16GB+ recommended.

---

## 📊 Evaluation
- **Primary Metric**: Spatial Holdout R² (Can the model predict DO in a completely new geological area?).
- **Success**: R² > 0.65.
