"""
Create XGBoost version with DO saturation conversion and no imputation
"""
import json

notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.8.0"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# DO Prediction - XGBoost with Saturation Conversion\n",
            "\n",
            "## Key Features:\n",
            "1. ✅ **Converts DO saturation % to mg/L** (preserves more data)\n",
            "2. ✅ **No imputation** - XGBoost handles missing values natively\n",
            "3. ✅ **Uses temperature** for accurate DO saturation conversion\n",
            "4. ✅ **Leverages sparse data** - XGBoost is optimized for this\n",
            "\n",
            "---"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import warnings\n",
            "warnings.filterwarnings('ignore')\n",
            "\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error\n",
            "import xgboost as xgb\n",
            "\n",
            "plt.style.use('seaborn-v0_8-darkgrid')\n",
            "RANDOM_STATE = 42\n",
            "np.random.seed(RANDOM_STATE)\n",
            "\n",
            "print('✓ Libraries imported')"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. DO Saturation Conversion Function"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def convert_do_saturation_to_mgl(saturation_pct, temp_celsius, elevation_m=0):\n",
            "    \"\"\"\n",
            "    Convert DO saturation % to mg/L using temperature and elevation\n",
            "    Based on standard limnology formulas\n",
            "    \"\"\"\n",
            "    # Handle missing values\n",
            "    if pd.isna(saturation_pct) or pd.isna(temp_celsius):\n",
            "        return np.nan\n",
            "    \n",
            "    # Atmospheric pressure correction for elevation\n",
            "    P0 = 101.325  # kPa at sea level\n",
            "    if pd.isna(elevation_m):\n",
            "        elevation_m = 0\n",
            "    pressure_kpa = P0 * np.exp(-elevation_m / 8400)\n",
            "    \n",
            "    # DO saturation at given temperature (simplified Weiss equation)\n",
            "    T_kelvin = temp_celsius + 273.15\n",
            "    \n",
            "    # Simplified formula for freshwater\n",
            "    # More accurate formula would use full Weiss equation\n",
            "    # This is a polynomial approximation\n",
            "    DO_sat_sea_level = 14.652 - 0.41022 * temp_celsius + 0.007991 * temp_celsius**2 - 0.000077774 * temp_celsius**3\n",
            "    \n",
            "    # Pressure correction\n",
            "    DO_sat = DO_sat_sea_level * (pressure_kpa / P0)\n",
            "    \n",
            "    # Convert saturation % to mg/L\n",
            "    DO_mgl = (saturation_pct / 100.0) * DO_sat\n",
            "    \n",
            "    return DO_mgl\n",
            "\n",
            "# Test the function\n",
            "print('DO Conversion Examples:')\n",
            "print(f'  80% at 20°C: {convert_do_saturation_to_mgl(80, 20, 0):.2f} mg/L')\n",
            "print(f'  100% at 10°C: {convert_do_saturation_to_mgl(100, 10, 0):.2f} mg/L')\n",
            "print(f'  100% at 25°C: {convert_do_saturation_to_mgl(100, 25, 0):.2f} mg/L')"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Data Loading"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Load key analytes\n",
            "KEY_ANALYTES = [\n",
            "    'Dissolved oxygen',\n",
            "    'Temperature, water',\n",
            "    'pH',\n",
            "    'Specific conductance',\n",
            "    'Total dissolved solids',\n",
            "    'Nitrate',\n",
            "    'Phosphorus',\n",
            "    'Ammonia and ammonium'\n",
            "]\n",
            "\n",
            "print(f'Loading data with {len(KEY_ANALYTES)} analytes...')\n",
            "print('This will take several minutes...')"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "chunk_size = 500000\n",
            "chunks = []\n",
            "chunk_count = 0\n",
            "\n",
            "for chunk in pd.read_csv('filtered_DO_18GB.csv', chunksize=chunk_size, low_memory=False):\n",
            "    filtered = chunk[chunk['CharacteristicName'].isin(KEY_ANALYTES)].copy()\n",
            "    \n",
            "    if len(filtered) > 0:\n",
            "        chunks.append(filtered)\n",
            "    \n",
            "    chunk_count += 1\n",
            "    if chunk_count % 10 == 0:\n",
            "        print(f'  Processed {chunk_count} chunks...')\n",
            "\n",
            "df = pd.concat(chunks, ignore_index=True)\n",
            "print(f'\\n✓ Loaded {len(df):,} rows')\n",
            "print(f'Unique sites: {df[\"MonitoringLocationIdentifier\"].nunique():,}')"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Data Preparation & Pivoting"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Prepare data\n",
            "df['ActivityStartDate'] = pd.to_datetime(df['ActivityStartDate'])\n",
            "df['Value'] = pd.to_numeric(df['ResultMeasureValue'], errors='coerce')\n",
            "df['Unit'] = df['ResultMeasure/MeasureUnitCode']\n",
            "\n",
            "# Map analytes\n",
            "analyte_mapping = {\n",
            "    'Dissolved oxygen': 'DO',\n",
            "    'Temperature, water': 'Water_Temp',\n",
            "    'pH': 'pH',\n",
            "    'Specific conductance': 'Conductivity',\n",
            "    'Total dissolved solids': 'TDS',\n",
            "    'Nitrate': 'Nitrate',\n",
            "    'Phosphorus': 'Phosphorus',\n",
            "    'Ammonia and ammonium': 'Ammonia'\n",
            "}\n",
            "\n",
            "df['Analyte_Std'] = df['CharacteristicName'].map(analyte_mapping)\n",
            "\n",
            "print('Pivoting data...')\n",
            "df_pivot = df.pivot_table(\n",
            "    index=['MonitoringLocationIdentifier', 'ActivityStartDate',\n",
            "           'ActivityLocation/LatitudeMeasure', 'ActivityLocation/LongitudeMeasure'],\n",
            "    columns='Analyte_Std',\n",
            "    values='Value',\n",
            "    aggfunc='mean'\n",
            ").reset_index()\n",
            "\n",
            "df_pivot = df_pivot.rename(columns={\n",
            "    'ActivityLocation/LatitudeMeasure': 'Latitude',\n",
            "    'ActivityLocation/LongitudeMeasure': 'Longitude',\n",
            "    'ActivityStartDate': 'Date'\n",
            "})\n",
            "\n",
            "print(f'✓ Pivoted shape: {df_pivot.shape}')"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. DO Saturation Conversion\n",
            "\n",
            "**Key Step**: Convert DO saturation % to mg/L using water temperature"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Get DO values with their units from original data\n",
            "do_with_units = df[df['Analyte_Std'] == 'DO'][[\n",
            "    'MonitoringLocationIdentifier', 'ActivityStartDate', 'Value', 'Unit'\n",
            "]].copy()\n",
            "do_with_units = do_with_units.rename(columns={'ActivityStartDate': 'Date', 'Value': 'DO_raw', 'Unit': 'DO_unit'})\n",
            "\n",
            "# Merge with pivoted data to get temperature\n",
            "df_pivot = df_pivot.merge(do_with_units, on=['MonitoringLocationIdentifier', 'Date'], how='left')\n",
            "\n",
            "print('Converting DO saturation % to mg/L...')\n",
            "print(f'\\nDO unit distribution:')\n",
            "print(df_pivot['DO_unit'].value_counts())\n",
            "\n",
            "# Convert saturation % to mg/L\n",
            "saturation_mask = df_pivot['DO_unit'] == '% saturatn'\n",
            "n_saturation = saturation_mask.sum()\n",
            "\n",
            "print(f'\\nConverting {n_saturation:,} saturation % values...')\n",
            "\n",
            "# For saturation values, convert using temperature\n",
            "for idx in df_pivot[saturation_mask].index:\n",
            "    sat_pct = df_pivot.loc[idx, 'DO_raw']\n",
            "    temp = df_pivot.loc[idx, 'Water_Temp']\n",
            "    \n",
            "    if pd.notna(sat_pct) and pd.notna(temp):\n",
            "        do_mgl = convert_do_saturation_to_mgl(sat_pct, temp, 0)\n",
            "        df_pivot.loc[idx, 'DO'] = do_mgl\n",
            "    else:\n",
            "        # Can't convert without temperature\n",
            "        df_pivot.loc[idx, 'DO'] = np.nan\n",
            "\n",
            "# For mg/L values, use as-is\n",
            "mgl_mask = df_pivot['DO_unit'] == 'mg/l'\n",
            "df_pivot.loc[mgl_mask, 'DO'] = df_pivot.loc[mgl_mask, 'DO_raw']\n",
            "\n",
            "print(f'\\n✓ Conversion complete')\n",
            "print(f'Total DO values: {df_pivot[\"DO\"].notna().sum():,}')\n",
            "print(f'  From mg/L: {mgl_mask.sum():,}')\n",
            "print(f'  From saturation: {(saturation_mask & df_pivot[\"DO\"].notna()).sum():,}')\n",
            "\n",
            "# Drop temporary columns\n",
            "df_pivot = df_pivot.drop(['DO_raw', 'DO_unit'], axis=1)"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Validate DO Range"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('DO Statistics:')\n",
            "print(f'  Count: {df_pivot[\"DO\"].count():,}')\n",
            "print(f'  Mean: {df_pivot[\"DO\"].mean():.2f} mg/L')\n",
            "print(f'  Median: {df_pivot[\"DO\"].median():.2f} mg/L')\n",
            "print(f'  Std: {df_pivot[\"DO\"].std():.2f} mg/L')\n",
            "print(f'  Range: {df_pivot[\"DO\"].min():.2f} - {df_pivot[\"DO\"].max():.2f} mg/L')\n",
            "\n",
            "# Validate range (0-20 mg/L is reasonable)\n",
            "outliers = ((df_pivot['DO'] < 0) | (df_pivot['DO'] > 20)) & df_pivot['DO'].notna()\n",
            "print(f'\\nOutliers (< 0 or > 20 mg/L): {outliers.sum()}')\n",
            "\n",
            "if outliers.sum() > 0:\n",
            "    print('Removing outliers...')\n",
            "    df_pivot.loc[outliers, 'DO'] = np.nan\n",
            "    print(f'Valid DO values remaining: {df_pivot[\"DO\"].notna().sum():,}')"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Feature Engineering"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Temporal features\n",
            "df_pivot['Year'] = df_pivot['Date'].dt.year\n",
            "df_pivot['Month'] = df_pivot['Date'].dt.month\n",
            "df_pivot['DayOfYear'] = df_pivot['Date'].dt.dayofyear\n",
            "df_pivot['Season'] = df_pivot['Month'].apply(lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3)\n",
            "df_pivot['Month_sin'] = np.sin(2 * np.pi * df_pivot['Month'] / 12)\n",
            "df_pivot['Month_cos'] = np.cos(2 * np.pi * df_pivot['Month'] / 12)\n",
            "\n",
            "# Weather data\n",
            "weather_cols = ['T2M', 'RH2M', 'WS10M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN']\n",
            "weather_data = df[['MonitoringLocationIdentifier', 'ActivityStartDate'] + weather_cols].drop_duplicates()\n",
            "weather_data = weather_data.rename(columns={'ActivityStartDate': 'Date'})\n",
            "df_pivot = df_pivot.merge(weather_data, on=['MonitoringLocationIdentifier', 'Date'], how='left')\n",
            "\n",
            "for col in weather_cols:\n",
            "    if col in df_pivot.columns:\n",
            "        df_pivot[col] = df_pivot[col].replace(-999.0, np.nan)\n",
            "\n",
            "print('✓ Feature engineering complete')"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Prepare Data (NO IMPUTATION)\n",
            "\n",
            "**XGBoost handles missing values natively** - no need for imputation!"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Define features\n",
            "metadata_cols = ['MonitoringLocationIdentifier', 'Date']\n",
            "target_col = 'DO'\n",
            "feature_cols = [col for col in df_pivot.columns if col not in metadata_cols + [target_col]]\n",
            "\n",
            "# Extract\n",
            "y = df_pivot[target_col].copy()\n",
            "X = df_pivot[feature_cols].copy()\n",
            "sites = df_pivot['MonitoringLocationIdentifier'].copy()\n",
            "\n",
            "# Remove rows where DO is missing\n",
            "mask = y.notna()\n",
            "X = X[mask].reset_index(drop=True)\n",
            "y = y[mask].reset_index(drop=True)\n",
            "sites = sites[mask].reset_index(drop=True)\n",
            "\n",
            "print(f'Data for modeling:')\n",
            "print(f'  Rows: {len(X):,}')\n",
            "print(f'  Features: {X.shape[1]}')\n",
            "print(f'  Sites: {sites.nunique():,}')\n",
            "\n",
            "# Check missingness in features\n",
            "print(f'\\nFeature completeness:')\n",
            "for col in X.columns:\n",
            "    pct = (X[col].notna().sum() / len(X)) * 100\n",
            "    print(f'  {col:<25} {pct:>5.1f}%')"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 8. Data Splitting"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Three-way split by sites\n",
            "unique_sites_list = sites.unique()\n",
            "n_holdout_sites = int(len(unique_sites_list) * 0.10)\n",
            "\n",
            "np.random.seed(RANDOM_STATE)\n",
            "holdout_sites = np.random.choice(unique_sites_list, size=n_holdout_sites, replace=False)\n",
            "\n",
            "holdout_mask = sites.isin(holdout_sites)\n",
            "X_holdout = X[holdout_mask].copy()\n",
            "y_holdout = y[holdout_mask].copy()\n",
            "\n",
            "X_remaining = X[~holdout_mask].copy()\n",
            "y_remaining = y[~holdout_mask].copy()\n",
            "\n",
            "X_train, X_test, y_train, y_test = train_test_split(\n",
            "    X_remaining, y_remaining, test_size=0.20, random_state=RANDOM_STATE\n",
            ")\n",
            "\n",
            "print(f'Data split:')\n",
            "print(f'  Train: {len(X_train):,}')\n",
            "print(f'  Test: {len(X_test):,}')\n",
            "print(f'  Holdout: {len(X_holdout):,}')"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 9. XGBoost Training\n",
            "\n",
            "**No preprocessing needed** - XGBoost handles missing values!"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('Training XGBoost...')\n",
            "\n",
            "xgb_model = xgb.XGBRegressor(\n",
            "    objective='reg:squarederror',\n",
            "    max_depth=7,\n",
            "    learning_rate=0.05,\n",
            "    n_estimators=500,\n",
            "    subsample=0.8,\n",
            "    colsample_bytree=0.8,\n",
            "    min_child_weight=3,\n",
            "    gamma=0.1,\n",
            "    random_state=RANDOM_STATE,\n",
            "    n_jobs=-1,\n",
            "    tree_method='hist',  # Faster for large datasets\n",
            "    enable_categorical=False\n",
            ")\n",
            "\n",
            "xgb_model.fit(\n",
            "    X_train, y_train,\n",
            "    eval_set=[(X_train, y_train), (X_test, y_test)],\n",
            "    eval_metric='rmse',\n",
            "    early_stopping_rounds=50,\n",
            "    verbose=False\n",
            ")\n",
            "\n",
            "print(f'✓ Training complete')\n",
            "print(f'Best iteration: {xgb_model.best_iteration}')"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 10. Evaluation"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Evaluate on all sets\n",
            "results = {}\n",
            "\n",
            "for set_name, X_set, y_set in [('Train', X_train, y_train), ('Test', X_test, y_test), ('Holdout', X_holdout, y_holdout)]:\n",
            "    y_pred = xgb_model.predict(X_set)\n",
            "    results[set_name] = {\n",
            "        'RMSE': np.sqrt(mean_squared_error(y_set, y_pred)),\n",
            "        'R2': r2_score(y_set, y_pred),\n",
            "        'MAE': mean_absolute_error(y_set, y_pred),\n",
            "        'predictions': y_pred\n",
            "    }\n",
            "\n",
            "print(f'\\n{\"=\"*70}')\n",
            "print(f'XGBoost Performance (with DO Saturation Conversion)')\n",
            "print(f'{\"=\"*70}')\n",
            "print(f'{\"Set\":<15} {\"RMSE\":<15} {\"R²\":<15} {\"MAE\":<15}')\n",
            "print(f'{\"-\"*70}')\n",
            "for set_name in ['Train', 'Test', 'Holdout']:\n",
            "    m = results[set_name]\n",
            "    print(f'{set_name:<15} {m[\"RMSE\"]:<15.4f} {m[\"R2\"]:<15.4f} {m[\"MAE\"]:<15.4f}')\n",
            "print(f'{\"=\"*70}')"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 11. Feature Importance"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "importance_df = pd.DataFrame({\n",
            "    'feature': X_train.columns,\n",
            "    'importance': xgb_model.feature_importances_\n",
            "}).sort_values('importance', ascending=False)\n",
            "\n",
            "print('\\nTop 15 Features:')\n",
            "for idx, row in importance_df.head(15).iterrows():\n",
            "    print(f'  {row[\"feature\"]:<30} {row[\"importance\"]:>10.4f}')\n",
            "\n",
            "plt.figure(figsize=(12, 8))\n",
            "top_features = importance_df.head(20)\n",
            "plt.barh(top_features['feature'], top_features['importance'])\n",
            "plt.xlabel('Importance')\n",
            "plt.title('XGBoost - Top 20 Feature Importance')\n",
            "plt.gca().invert_yaxis()\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 12. Visualizations"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
            "\n",
            "for i, (set_name, y_true, y_pred) in enumerate([\n",
            "    ('Train', y_train, results['Train']['predictions']),\n",
            "    ('Test', y_test, results['Test']['predictions']),\n",
            "    ('Holdout', y_holdout, results['Holdout']['predictions'])\n",
            "]):\n",
            "    axes[i].scatter(y_true, y_pred, alpha=0.3, s=10)\n",
            "    min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())\n",
            "    axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)\n",
            "    axes[i].set_xlabel('Actual DO (mg/L)')\n",
            "    axes[i].set_ylabel('Predicted DO (mg/L)')\n",
            "    axes[i].set_title(f'{set_name}\\nR²: {results[set_name][\"R2\"]:.4f}, RMSE: {results[set_name][\"RMSE\"]:.4f}')\n",
            "    axes[i].grid(True, alpha=0.3)\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Summary\n",
            "\n",
            "**Advantages of this approach:**\n",
            "1. ✅ **More data** - Converted saturation % instead of excluding\n",
            "2. ✅ **No imputation** - XGBoost handles missing values natively\n",
            "3. ✅ **Faster** - No preprocessing overhead\n",
            "4. ✅ **Accurate conversion** - Used temperature for DO saturation\n",
            "\n",
            "**Key metrics to check:**\n",
            "- RMSE should be 1-3 mg/L\n",
            "- R² should be 0.6-0.8 for test set\n",
            "- Holdout R² should be >0.5 (spatial generalization)"
        ]
    }
]

notebook['cells'] = cells

with open('DO_prediction_XGBoost_with_conversion.ipynb', 'w') as f:
    json.dump(notebook, f, indent=1)

print("✓ Created DO_prediction_XGBoost_with_conversion.ipynb")
print("\nKey features:")
print("  1. Converts DO saturation % to mg/L using temperature")
print("  2. No imputation - XGBoost handles missing values")
print("  3. Preserves more data")
print("  4. Faster execution")
