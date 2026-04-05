
import pandas as pd
import numpy as np
import os

target_dir = "data/XGBoost_with_conversion"
os.makedirs(target_dir, exist_ok=True)

FILE_PATH = 'filtered_DO_18GB.csv'

# 1. LOAD FULL DATA (Matching Baseline)
print(f"Loading {FILE_PATH} (Full Load)...")
# Note: Baseline used low_memory=False
df = pd.read_csv(FILE_PATH, low_memory=False)
print(f"Raw Shape: {df.shape}")

# 2. FILTER ANALYTES
KEY_ANALYTES = [
    'Dissolved oxygen', 'Temperature, water', 'pH', 'Specific conductance',
    'Total dissolved solids', 'Nitrate', 'Phosphorus', 'Ammonia and ammonium'
]
df = df[df['CharacteristicName'].isin(KEY_ANALYTES)].copy()
print(f"Filtered Shape (Key Analytes): {df.shape}")

# 3. PREPROCESS
print("Preprocessing...")
df['ActivityStartDate'] = pd.to_datetime(df['ActivityStartDate'])
df['Value'] = pd.to_numeric(df['ResultMeasureValue'], errors='coerce')
df['Unit'] = df['ResultMeasure/MeasureUnitCode']

analyte_map = {
    'Dissolved oxygen': 'DO',
    'Temperature, water': 'Water_Temp',
    'pH': 'pH',
    'Specific conductance': 'Conductivity',
    'Total dissolved solids': 'TDS',
    'Nitrate': 'Nitrate',
    'Phosphorus': 'Phosphorus',
    'Ammonia and ammonium': 'Ammonia'
}
df['Analyte_Std'] = df['CharacteristicName'].map(analyte_map)

# 4. PIVOT
print("Pivoting...")
# Baseline Pivot Logic:
# index=['MonitoringLocationIdentifier', 'ActivityStartDate', 'ActivityLocation/LatitudeMeasure', 'ActivityLocation/LongitudeMeasure']
df_pivot = df.pivot_table(
    index=['MonitoringLocationIdentifier', 'ActivityStartDate', 'ActivityLocation/LatitudeMeasure', 'ActivityLocation/LongitudeMeasure'],
    columns='Analyte_Std', values='Value', aggfunc='mean'
).reset_index()

df_pivot.rename(columns={
    'ActivityLocation/LatitudeMeasure': 'Latitude',
    'ActivityLocation/LongitudeMeasure': 'Longitude',
    'ActivityStartDate': 'Date'
}, inplace=True)
print(f"Pivoted Shape: {df_pivot.shape}")

# 5. MERGE UNITS (For DO) & CONVERSION
# Extract DO units from original (pre-pivot)
# We need to be careful: If a site has multiple measurements, we need the unit associated with the value.
# Aggregation 'mean' might mix values from different units (rare but possible).
# Baseline solution:
# do_units = df[df['Analyte_Std'] == 'DO'][['MonitoringLocationIdentifier', 'ActivityStartDate', 'Unit']].drop_duplicates()
do_units = df[df['Analyte_Std'] == 'DO'][['MonitoringLocationIdentifier', 'ActivityStartDate', 'Unit']].drop_duplicates(subset=['MonitoringLocationIdentifier', 'ActivityStartDate'])
do_units.rename(columns={'ActivityStartDate': 'Date'}, inplace=True)

df_pivot = df_pivot.merge(do_units, on=['MonitoringLocationIdentifier', 'Date'], how='left')
print(f"Shape after Unit merge: {df_pivot.shape}")

# CONVERSION
print("Converting Units...")
# Baseline logic:
# saturation_mask = df_pivot['DO_unit'] == '% saturatn'
mask_sat = df_pivot['Unit'] == '% saturatn'

# Logic to calculate DO_mgl
def convert_vec(sats, temps):
    # Weiss simplified
    DO_sat_sea_level = 14.652 - 0.41022 * temps + 0.007991 * temps**2 - 0.000077774 * temps**3
    # P correction (elev=0)
    # pressure_kpa = 101.325
    return (sats / 100.0) * DO_sat_sea_level

valid = mask_sat & df_pivot['DO'].notna() & df_pivot['Water_Temp'].notna()
if valid.sum() > 0:
    print(f"Converting {valid.sum()} saturation values...")
    df_pivot.loc[valid, 'DO'] = convert_vec(df_pivot.loc[valid, 'DO'], df_pivot.loc[valid, 'Water_Temp'])

# 6. OUTLIERS
# Baseline: outliers = ((df_pivot['DO'] < 0) | (df_pivot['DO'] > 20)) & df_pivot['DO'].notna()
pre_clean = df_pivot['DO'].notna().sum()
df_pivot.loc[(df_pivot['DO'] < 0) | (df_pivot['DO'] > 20), 'DO'] = np.nan
post_clean = df_pivot['DO'].notna().sum()
print(f"Cleaned {pre_clean - post_clean} outliers.")

# 7. WEATHER MERGE
# Extract from ORIGINAL df (before analyte filter if possible, but we loaded full df, then filtered.)
# Wait, 'df' IS filtered now.
# Does 'filtered_DO_18GB.csv' have weather as columns?
# Yes, we verified T2M is a column.
# We need to extract unique weather per site-date from the FILTERED df (since that's what we have).
# This assumes Weather cols are populated on the WQ rows.
weather_cols = ['T2M', 'RH2M', 'WS10M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN']
w_df = df[['MonitoringLocationIdentifier', 'ActivityStartDate'] + [c for c in weather_cols if c in df.columns]].drop_duplicates()
w_df.rename(columns={'ActivityStartDate': 'Date'}, inplace=True)

df_pivot = df_pivot.merge(w_df, on=['MonitoringLocationIdentifier', 'Date'], how='left')

# Handle -999
for c in weather_cols:
    if c in df_pivot.columns:
        df_pivot[c] = df_pivot[c].replace(-999.0, np.nan)

# 8. EXPORT
df_final = df_pivot.dropna(subset=['DO'])
out_path = f"{target_dir}/data_preprocessed.csv"
df_final.to_csv(out_path, index=False)
print(f"Saved {len(df_final)} rows to {out_path}")
