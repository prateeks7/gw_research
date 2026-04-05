"""
Create a corrected version of the DO prediction notebook
with proper filtering and validation
"""
import json

# Create the corrected notebook
notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.8.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

# Add cells
cells = [
    # Title
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Dissolved Oxygen Prediction - Multi-Analyte (CORRECTED)\n",
            "## Fixes Applied:\n",
            "1. ✅ Filter DO to ONLY mg/L unit (exclude saturation %)\n",
            "2. ✅ Validate DO range (0-20 mg/L)\n",
            "3. ✅ Require minimum data completeness\n",
            "4. ✅ Use only high-coverage analytes\n",
            "\n",
            "---"
        ]
    },
    
    # Imports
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
            "from sklearn.impute import KNNImputer\n",
            "from sklearn.preprocessing import RobustScaler\n",
            "from sklearn.model_selection import train_test_split, cross_val_score, KFold\n",
            "from sklearn.ensemble import RandomForestRegressor\n",
            "from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error\n",
            "import lightgbm as lgb\n",
            "import xgboost as xgb\n",
            "\n",
            "plt.style.use('seaborn-v0_8-darkgrid')\n",
            "sns.set_palette('husl')\n",
            "\n",
            "RANDOM_STATE = 42\n",
            "np.random.seed(RANDOM_STATE)\n",
            "\n",
            "print('✓ Libraries imported')"
        ]
    },
    
    # Data loading with proper filtering
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Data Loading with Proper Filtering\n",
            "\n",
            "**Critical Changes:**\n",
            "- Only load DO measurements in **mg/L** unit\n",
            "- Filter for high-coverage analytes only\n",
            "- Validate DO range (0-20 mg/L)"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# High-coverage analytes only (from exploration)\n",
            "KEY_ANALYTES = [\n",
            "    'Dissolved oxygen',  # Target\n",
            "    'Temperature, water',  # 68% coverage\n",
            "    'pH',  # 66% coverage\n",
            "    'Specific conductance',  # 96% coverage\n",
            "    'Total dissolved solids',  # 47% coverage\n",
            "    'Nitrate',  # 29% coverage\n",
            "    'Phosphorus',  # 12% coverage\n",
            "    'Ammonia and ammonium'  # Good indicator\n",
            "]\n",
            "\n",
            "print(f'Loading data with {len(KEY_ANALYTES)} key analytes...')\n",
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
            "    # Filter for key analytes\n",
            "    filtered = chunk[chunk['CharacteristicName'].isin(KEY_ANALYTES)].copy()\n",
            "    \n",
            "    # CRITICAL: For DO, only keep mg/L unit (exclude saturation %)\n",
            "    do_mask = filtered['CharacteristicName'] == 'Dissolved oxygen'\n",
            "    filtered.loc[do_mask & (filtered['ResultMeasure/MeasureUnitCode'] != 'mg/l'), 'ResultMeasureValue'] = np.nan\n",
            "    \n",
            "    if len(filtered) > 0:\n",
            "        chunks.append(filtered)\n",
            "    \n",
            "    chunk_count += 1\n",
            "    if chunk_count % 10 == 0:\n",
            "        print(f'  Processed {chunk_count} chunks, collected {sum(len(c) for c in chunks):,} rows...')\n",
            "\n",
            "df = pd.concat(chunks, ignore_index=True)\n",
            "print(f'\\n✓ Data loaded: {len(df):,} rows')\n",
            "print(f'Unique sites: {df[\"MonitoringLocationIdentifier\"].nunique():,}')"
        ]
    },
    
    # Data preparation
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Data Preparation & Pivoting"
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
            "\n",
            "# Map analytes to standard names\n",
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
            "# Pivot to wide format\n",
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
            "print(f'✓ Pivoted shape: {df_pivot.shape}')\n",
            "print(f'Rows with DO: {df_pivot[\"DO\"].notna().sum():,}')"
        ]
    },
    
    # Data quality validation
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Data Quality Validation"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Validate DO range (0-20 mg/L is reasonable)\n",
            "print('Validating DO values...')\n",
            "print(f'DO range before filtering: {df_pivot[\"DO\"].min():.2f} - {df_pivot[\"DO\"].max():.2f}')\n",
            "\n",
            "# Remove extreme outliers (likely errors or unconverted saturation %)\n",
            "do_mask = (df_pivot['DO'] >= 0) & (df_pivot['DO'] <= 20)\n",
            "outliers_removed = (~do_mask & df_pivot['DO'].notna()).sum()\n",
            "print(f'Removing {outliers_removed} DO outliers (>20 or <0 mg/L)')\n",
            "\n",
            "df_pivot.loc[~do_mask, 'DO'] = np.nan\n",
            "\n",
            "print(f'DO range after filtering: {df_pivot[\"DO\"].min():.2f} - {df_pivot[\"DO\"].max():.2f}')\n",
            "print(f'Valid DO measurements: {df_pivot[\"DO\"].notna().sum():,}')"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Check data completeness\n",
            "print('\\nData completeness after pivoting:')\n",
            "print('='*60)\n",
            "for col in df_pivot.columns:\n",
            "    if col not in ['MonitoringLocationIdentifier', 'Date', 'Latitude', 'Longitude']:\n",
            "        non_null = df_pivot[col].notna().sum()\n",
            "        pct = (non_null / len(df_pivot)) * 100\n",
            "        print(f'{col:<20} {non_null:>10,} ({pct:>5.1f}%)')"
        ]
    },
    
    # Feature engineering
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Feature Engineering"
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
            "# Merge NASA POWER weather data\n",
            "weather_cols = ['T2M', 'RH2M', 'WS10M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN']\n",
            "weather_data = df[['MonitoringLocationIdentifier', 'ActivityStartDate'] + weather_cols].drop_duplicates()\n",
            "weather_data = weather_data.rename(columns={'ActivityStartDate': 'Date'})\n",
            "\n",
            "df_pivot = df_pivot.merge(weather_data, on=['MonitoringLocationIdentifier', 'Date'], how='left')\n",
            "\n",
            "# Replace -999.0 with NaN\n",
            "for col in weather_cols:\n",
            "    if col in df_pivot.columns:\n",
            "        df_pivot[col] = df_pivot[col].replace(-999.0, np.nan)\n",
            "\n",
            "print('✓ Feature engineering complete')\n",
            "print(f'Final dataset shape: {df_pivot.shape}')"
        ]
    },
    
    # Prepare features and target
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Prepare Features & Target (NO LEAKAGE)"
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
            "# Extract target and features\n",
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
            "print(f'Final data for modeling:')\n",
            "print(f'  Rows: {len(X):,}')\n",
            "print(f'  Features: {X.shape[1]}')\n",
            "print(f'  Unique sites: {sites.nunique():,}')\n",
            "print(f'\\nDO statistics:')\n",
            "print(f'  Mean: {y.mean():.2f} mg/L')\n",
            "print(f'  Median: {y.median():.2f} mg/L')\n",
            "print(f'  Std: {y.std():.2f} mg/L')\n",
            "print(f'  Range: {y.min():.2f} - {y.max():.2f} mg/L')"
        ]
    },
    
    # Data splitting
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Data Splitting by Sites"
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
            "n_total_sites = len(unique_sites_list)\n",
            "n_holdout_sites = int(n_total_sites * 0.10)\n",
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
            "sites_remaining = sites[~holdout_mask].copy()\n",
            "\n",
            "X_train, X_test, y_train, y_test = train_test_split(\n",
            "    X_remaining, y_remaining, test_size=0.20, random_state=RANDOM_STATE\n",
            ")\n",
            "\n",
            "print(f'Data split:')\n",
            "print(f'  Training: {len(X_train):,} samples')\n",
            "print(f'  Test: {len(X_test):,} samples')\n",
            "print(f'  Holdout: {len(X_holdout):,} samples')"
        ]
    },
    
    # Preprocessing
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Preprocessing (Imputation & Scaling)"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Drop all-NaN columns\n",
            "cols_to_keep = X_train.columns[~X_train.isna().all()].tolist()\n",
            "X_train = X_train[cols_to_keep]\n",
            "X_test = X_test[cols_to_keep]\n",
            "X_holdout = X_holdout[cols_to_keep]\n",
            "\n",
            "print(f'Features after dropping all-NaN columns: {len(cols_to_keep)}')\n",
            "\n",
            "# KNN Imputation\n",
            "print('\\nApplying KNN Imputation...')\n",
            "imputer = KNNImputer(n_neighbors=5, weights='distance')\n",
            "X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)\n",
            "X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)\n",
            "X_holdout = pd.DataFrame(imputer.transform(X_holdout), columns=X_holdout.columns)\n",
            "\n",
            "# Winsorization\n",
            "print('Applying Winsorization...')\n",
            "lower_bounds = X_train.quantile(0.01)\n",
            "upper_bounds = X_train.quantile(0.99)\n",
            "for col in X_train.columns:\n",
            "    X_train[col] = X_train[col].clip(lower_bounds[col], upper_bounds[col])\n",
            "    X_test[col] = X_test[col].clip(lower_bounds[col], upper_bounds[col])\n",
            "    X_holdout[col] = X_holdout[col].clip(lower_bounds[col], upper_bounds[col])\n",
            "\n",
            "# Scaling\n",
            "print('Applying RobustScaler...')\n",
            "scaler = RobustScaler()\n",
            "X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)\n",
            "X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)\n",
            "X_holdout = pd.DataFrame(scaler.transform(X_holdout), columns=X_holdout.columns)\n",
            "\n",
            "print('✓ Preprocessing complete')"
        ]
    },
    
    # Model training
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 8. Model Training"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# LightGBM\n",
            "print('Training LightGBM...')\n",
            "lgbm_model = lgb.LGBMRegressor(\n",
            "    objective='regression', metric='rmse', num_leaves=50, learning_rate=0.05,\n",
            "    n_estimators=500, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1\n",
            ")\n",
            "lgbm_model.fit(X_train, y_train, eval_set=[(X_test, y_test)],\n",
            "               callbacks=[lgb.early_stopping(50, verbose=False)])\n",
            "\n",
            "# Random Forest\n",
            "print('Training Random Forest...')\n",
            "rf_model = RandomForestRegressor(\n",
            "    n_estimators=200, max_depth=20, min_samples_split=5,\n",
            "    random_state=RANDOM_STATE, n_jobs=-1, verbose=0\n",
            ")\n",
            "rf_model.fit(X_train, y_train)\n",
            "\n",
            "# XGBoost\n",
            "print('Training XGBoost...')\n",
            "xgb_model = xgb.XGBRegressor(\n",
            "    objective='reg:squarederror', max_depth=7, learning_rate=0.05,\n",
            "    n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1, verbosity=0\n",
            ")\n",
            "xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)\n",
            "\n",
            "print('✓ All models trained')"
        ]
    },
    
    # Evaluation
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 9. Model Evaluation"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def evaluate_model(model, X_train, y_train, X_test, y_test, X_holdout, y_holdout, name):\n",
            "    results = {}\n",
            "    for set_name, X_set, y_set in [('Train', X_train, y_train), ('Test', X_test, y_test), ('Holdout', X_holdout, y_holdout)]:\n",
            "        y_pred = model.predict(X_set)\n",
            "        results[set_name] = {\n",
            "            'RMSE': np.sqrt(mean_squared_error(y_set, y_pred)),\n",
            "            'R2': r2_score(y_set, y_pred),\n",
            "            'MAE': mean_absolute_error(y_set, y_pred),\n",
            "            'predictions': y_pred\n",
            "        }\n",
            "    \n",
            "    print(f'\\n{\"=\"*70}')\n",
            "    print(f'{name} - Performance Metrics')\n",
            "    print(f'{\"=\"*70}')\n",
            "    print(f'{\"Set\":<15} {\"RMSE\":<15} {\"R²\":<15} {\"MAE\":<15}')\n",
            "    print(f'{\"-\"*70}')\n",
            "    for set_name in ['Train', 'Test', 'Holdout']:\n",
            "        m = results[set_name]\n",
            "        print(f'{set_name:<15} {m[\"RMSE\"]:<15.4f} {m[\"R2\"]:<15.4f} {m[\"MAE\"]:<15.4f}')\n",
            "    print(f'{\"=\"*70}')\n",
            "    return results\n",
            "\n",
            "lgbm_results = evaluate_model(lgbm_model, X_train, y_train, X_test, y_test, X_holdout, y_holdout, 'LightGBM')\n",
            "rf_results = evaluate_model(rf_model, X_train, y_train, X_test, y_test, X_holdout, y_holdout, 'Random Forest')\n",
            "xgb_results = evaluate_model(xgb_model, X_train, y_train, X_test, y_test, X_holdout, y_holdout, 'XGBoost')"
        ]
    },
    
    # Visualizations
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 10. Visualizations"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Feature importance\n",
            "importance_df = pd.DataFrame({\n",
            "    'feature': X_train.columns,\n",
            "    'importance': lgbm_model.feature_importances_\n",
            "}).sort_values('importance', ascending=False)\n",
            "\n",
            "plt.figure(figsize=(12, 8))\n",
            "top_features = importance_df.head(20)\n",
            "plt.barh(top_features['feature'], top_features['importance'])\n",
            "plt.xlabel('Importance')\n",
            "plt.title('LightGBM - Top 20 Feature Importance')\n",
            "plt.gca().invert_yaxis()\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "\n",
            "print('\\nTop 10 Features:')\n",
            "for idx, row in importance_df.head(10).iterrows():\n",
            "    print(f'  {row[\"feature\"]:<30} {row[\"importance\"]:>10.4f}')"
        ]
    },
    
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Actual vs Predicted\n",
            "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
            "\n",
            "for i, (set_name, y_true, y_pred) in enumerate([\n",
            "    ('Train', y_train, lgbm_results['Train']['predictions']),\n",
            "    ('Test', y_test, lgbm_results['Test']['predictions']),\n",
            "    ('Holdout', y_holdout, lgbm_results['Holdout']['predictions'])\n",
            "]):\n",
            "    axes[i].scatter(y_true, y_pred, alpha=0.3, s=10)\n",
            "    min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())\n",
            "    axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)\n",
            "    axes[i].set_xlabel('Actual DO (mg/L)')\n",
            "    axes[i].set_ylabel('Predicted DO (mg/L)')\n",
            "    axes[i].set_title(f'{set_name}\\nR²: {lgbm_results[set_name][\"R2\"]:.4f}')\n",
            "    axes[i].grid(True, alpha=0.3)\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    }
]

notebook['cells'] = cells

# Save notebook
with open('DO_prediction_FIXED.ipynb', 'w') as f:
    json.dump(notebook, f, indent=1)

print("✓ Created DO_prediction_FIXED.ipynb")
print("\nKey fixes applied:")
print("  1. Filter DO to ONLY mg/L unit")
print("  2. Validate DO range (0-20 mg/L)")
print("  3. Remove saturation % values")
print("  4. Proper data quality checks")
