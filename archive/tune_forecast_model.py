import pandas as pd
import numpy as np
import warnings
import os
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb

warnings.filterwarnings('ignore')
RANDOM_STATE = 124

def convert_do_saturation_to_mgl(saturation_pct, temp_celsius, elevation_m=0):
    if pd.isna(saturation_pct) or pd.isna(temp_celsius):
        return np.nan
    P0 = 101.325
    if pd.isna(elevation_m):
        elevation_m = 0
    pressure_kpa = P0 * np.exp(-elevation_m / 8400)
    DO_sat_sea_level = 14.652 - 0.41022 * temp_celsius + 0.007991 * temp_celsius**2 - 0.000077774 * temp_celsius**3
    DO_sat = DO_sat_sea_level * (pressure_kpa / P0)
    DO_mgl = (saturation_pct / 100.0) * DO_sat
    return DO_mgl

# Preprocessing Logic (Mirroring DO_prediction_Research_forecast_INTEGRATED)
def load_and_prep_forecast_data(filepath='filtered_DO_18GB.csv'):
    print(f"Loading data from {filepath} (No caching)...")
    
    KEY_ANALYTES = [
        'Dissolved oxygen', 'Temperature, water', 'pH', 'Specific conductance',
        'Total dissolved solids', 'Nitrate', 'Phosphorus', 'Ammonia and ammonium'
    ]
    chunk_size = 500000
    chunks = []
    for chunk in pd.read_csv(filepath, chunksize=chunk_size, low_memory=False):
        filtered = chunk[chunk['CharacteristicName'].isin(KEY_ANALYTES)].copy()
        if len(filtered) > 0:
            chunks.append(filtered)
    df = pd.concat(chunks, ignore_index=True)
    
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
    df_pivot = df_pivot.rename(columns={'ActivityLocation/LatitudeMeasure': 'Latitude', 'ActivityLocation/LongitudeMeasure': 'Longitude', 'ActivityStartDate': 'Date'})
    
    do_with_units = df[df['Analyte_Std'] == 'DO'][['MonitoringLocationIdentifier', 'ActivityStartDate', 'Value', 'Unit']].copy()
    do_with_units = do_with_units.rename(columns={'ActivityStartDate': 'Date', 'Value': 'DO_raw', 'Unit': 'DO_unit'})
    do_with_units = do_with_units.groupby(['MonitoringLocationIdentifier', 'Date']).first().reset_index()
    
    df_pivot = df_pivot.merge(do_with_units, on=['MonitoringLocationIdentifier', 'Date'], how='left')
    
    saturation_mask = df_pivot['DO_unit'] == '% saturatn'
    for idx in df_pivot[saturation_mask].index:
        sat_pct = df_pivot.loc[idx, 'DO_raw']
        temp = df_pivot.loc[idx, 'Water_Temp']
        if pd.notna(sat_pct) and pd.notna(temp):
            df_pivot.loc[idx, 'DO'] = convert_do_saturation_to_mgl(sat_pct, temp, 0)
        else:
            df_pivot.loc[idx, 'DO'] = np.nan
            
    mgl_mask = df_pivot['DO_unit'] == 'mg/l'
    df_pivot.loc[mgl_mask, 'DO'] = df_pivot.loc[mgl_mask, 'DO_raw']
    df_pivot = df_pivot.drop(['DO_raw', 'DO_unit'], axis=1)
    
    weather_cols = ['T2M', 'RH2M', 'WS10M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN']
    weather_data = df[['MonitoringLocationIdentifier', 'ActivityStartDate'] + weather_cols].drop_duplicates()
    weather_data = weather_data.rename(columns={'ActivityStartDate': 'Date'})
    df_pivot = df_pivot.merge(weather_data, on=['MonitoringLocationIdentifier', 'Date'], how='left')
    for col in weather_cols:
        if col in df_pivot.columns:
            df_pivot[col] = df_pivot[col].replace(-999.0, np.nan)

    # MANDATORY FEATURE ENGINEERING
    df_pivot['Year'] = df_pivot['Date'].dt.year
    df_pivot['Month'] = df_pivot['Date'].dt.month
    df_pivot['DayOfYear'] = df_pivot['Date'].dt.dayofyear
    df_pivot['Season'] = df_pivot['Month'].apply(lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3)
    df_pivot['Month_sin'] = np.sin(2 * np.pi * df_pivot['Month'] / 12)
    df_pivot['Month_cos'] = np.cos(2 * np.pi * df_pivot['Month'] / 12)
    
    # Apply strict DO range logic unconditionally
    outliers = ((df_pivot['DO'] < 0) | (df_pivot['DO'] > 20)) & df_pivot['DO'].notna()
    df_pivot.loc[outliers, 'DO'] = np.nan

    # Lags (FORECAST MODEL LOGIC)
    print("Generating Lag Features...")
    df_pivot = df_pivot.sort_values(['MonitoringLocationIdentifier', 'Date'])
    
    lag_targets = ['DO', 'Water_Temp']
    potential_lags = ['pH', 'Conductivity', 'Nitrate', 'Phosphorus', 'T2M', 'RH2M', 'WS10M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN']
    for p in potential_lags:
        if p in df_pivot.columns:
            lag_targets.append(p)
            
    for col in lag_targets:
        df_pivot[f'{col}_lag1'] = df_pivot.groupby('MonitoringLocationIdentifier')[col].shift(1)
        df_pivot[f'{col}_lag2'] = df_pivot.groupby('MonitoringLocationIdentifier')[col].shift(2)

    # Define features - KEY DIFFERENCE FOR FORECAST MODEL
    metadata_cols = ['MonitoringLocationIdentifier', 'Date', 'Unit']
    target_col = 'DO'
    # Forecast model excludes current values of these analytes
    cols_to_exclude = ['Ammonia', 'Conductivity', 'Nitrate', 'Phosphorus', 'TDS', 'Water_Temp', 'pH']
    
    feature_cols = [col for col in df_pivot.columns if col not in metadata_cols + [target_col] + cols_to_exclude and col not in ['Latitude', 'Longitude']]
    
    y = df_pivot[target_col].copy()
    X = df_pivot[feature_cols].copy()
    sites = df_pivot['MonitoringLocationIdentifier'].copy()
    
    mask = y.notna()
    X = X[mask].reset_index(drop=True)
    y = y[mask].reset_index(drop=True)
    sites = sites[mask].reset_index(drop=True)
    
    # Split
    unique_sites_list = sites.unique()
    n_holdout_sites = int(len(unique_sites_list) * 0.10)
    
    np.random.seed(RANDOM_STATE)
    holdout_sites = np.random.choice(unique_sites_list, size=n_holdout_sites, replace=False)
    holdout_mask = sites.isin(holdout_sites)
    
    X_holdout = X[holdout_mask].copy()
    y_holdout = y[holdout_mask].copy()
    
    X_remaining = X[~holdout_mask].copy()
    y_remaining = y[~holdout_mask].copy()
    
    X_train_val, X_test, y_train_val, y_test = train_test_split(X_remaining, y_remaining, test_size=0.20, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.125, random_state=RANDOM_STATE)

    return X_train, X_val, y_train, y_val, X_test, y_test, X_holdout, y_holdout

def tune_hyperparameters():
    X_train, X_val, y_train, y_val, X_test, y_test, X_holdout, y_holdout = load_and_prep_forecast_data()

    # Define hyperparameter sets to test
    experiment_configs = [
        {"name": "0_Original_Notebook_Params", "params": {"max_depth": 7, "learning_rate": 0.05, "n_estimators": 500, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "gamma": 0.1, "random_state": 64, "n_jobs": -1}},
        {"name": "2_Shallow_Fast", "params": {"max_depth": 5, "learning_rate": 0.1, "n_estimators": 500, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "gamma": 0.5}},
        {"name": "3_Deep_Conservative", "params": {"max_depth": 9, "learning_rate": 0.03, "n_estimators": 800, "min_child_weight": 7, "subsample": 0.7, "colsample_bytree": 0.7, "gamma": 0.1, "reg_lambda": 5.0}},
        {"name": "4_High_Regularization", "params": {"max_depth": 7, "learning_rate": 0.05, "n_estimators": 500, "min_child_weight": 7, "subsample": 0.8, "colsample_bytree": 0.8, "gamma": 1.0, "reg_alpha": 10.0, "reg_lambda": 10.0}},
        {"name": "5_Feature_Dropout", "params": {"max_depth": 7, "learning_rate": 0.05, "n_estimators": 500, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.5, "gamma": 0.1}},
        {"name": "6_High_Randomness", "params": {"max_depth": 7, "learning_rate": 0.05, "n_estimators": 500, "min_child_weight": 3, "subsample": 0.6, "colsample_bytree": 0.6, "gamma": 0.5}},
    ]

    results = []
    
    print("\n--- Starting Hyperparameter Tuning (Forecast Model) ---")
    for exp in experiment_configs:
        print(f"\nRunning Experiment: {exp['name']}")
        print(f"Params: {exp['params']}")
        
        start_time = time.time()
        
        model_params = {
            "tree_method": 'hist',
            "random_state": RANDOM_STATE,
            "early_stopping_rounds": 50,
            "eval_metric": "rmse"
        }
        model_params.update(exp['params'])
        
        model = xgb.XGBRegressor(**model_params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=False
        )
        
        train_time = time.time() - start_time
        
        # Evaluate
        def evaluate_set(X_set, y_set, prefix):
            preds = model.predict(X_set)
            rmse = np.sqrt(mean_squared_error(y_set, preds))
            r2 = r2_score(y_set, preds)
            return {f"{prefix}_RMSE": rmse, f"{prefix}_R2": r2}
            
        metrics = {}
        metrics.update(evaluate_set(X_train, y_train, "Train"))
        metrics.update(evaluate_set(X_val, y_val, "Val"))
        metrics.update(evaluate_set(X_test, y_test, "Test"))
        metrics.update(evaluate_set(X_holdout, y_holdout, "Holdout"))
        
        print(f"Result -> Val RMSE: {metrics['Val_RMSE']:.4f} | Test RMSE: {metrics['Test_RMSE']:.4f} | R2: {metrics['Val_R2']:.4f} | Time: {train_time:.1f}s")
        
        res_dict = {
            "Experiment": exp['name'],
            "Best_Iteration": model.best_iteration,
            "Train_Time_sec": train_time
        }
        res_dict.update(metrics)
        res_dict.update(exp['params'])
        results.append(res_dict)
        
    df_results = pd.DataFrame(results)
    df_results.sort_values("Val_RMSE", ascending=True, inplace=True)
    df_results.to_csv("forecast_hyperparam_results.csv", index=False)
    
    print("\n=== TUNING COMPLETE ===")
    print("Top 3 Configurations by RMSE:")
    print(df_results[['Experiment', 'Val_RMSE', 'Val_R2']].head(3))
    print("\nFull results saved to forecast_hyperparam_results.csv")

if __name__ == "__main__":
    tune_hyperparameters()
