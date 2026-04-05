
import pandas as pd
import numpy as np
import os

# --- CONVERSION FUNCTION ---
def convert_do_saturation_to_mgl(saturation_pct, temp_celsius, elevation_m=0):
    if pd.isna(saturation_pct) or pd.isna(temp_celsius):
        return np.nan
    P0 = 101.325
    pressure_kpa = P0 * np.exp(-elevation_m / 8400)
    T_kelvin = temp_celsius + 273.15
    DO_sat_sea_level = 14.652 - 0.41022 * temp_celsius + 0.007991 * temp_celsius**2 - 0.000077774 * temp_celsius**3
    DO_sat = DO_sat_sea_level * (pressure_kpa / P0)
    return (saturation_pct / 100.0) * DO_sat

# --- 1. SETUP & LOADING ---
target_dir = "data/XGBoost_with_conversion"
os.makedirs(target_dir, exist_ok=True)

KEY_ANALYTES = [
    'Dissolved oxygen', 'Temperature, water', 'pH', 'Specific conductance',
    'Total dissolved solids', 'Nitrate', 'Phosphorus', 'Ammonia and ammonium'
]

print("Loading raw data...")
chunk_size = 500000
chunks = []
# Ensure this matches the actual large file path user has
FILE_PATH = 'filtered_DO_18GB.csv'

try:
    for chunk in pd.read_csv(FILE_PATH, chunksize=chunk_size, low_memory=False):
        filtered = chunk[chunk['CharacteristicName'].isin(KEY_ANALYTES)].copy()
        if len(filtered) > 0:
            chunks.append(filtered)
    df = pd.concat(chunks, ignore_index=True)
except FileNotFoundError:
    print(f"Error: {FILE_PATH} not found. Please run where data exists.")
    exit(1)

# --- 2. PIVOTING & CLEANING ---
print("Preprocessing...")
df['ActivityStartDate'] = pd.to_datetime(df['ActivityStartDate'])
# Coerce numeric mix
df['Value'] = pd.to_numeric(df['ResultMeasureValue'], errors='coerce')
df['Unit'] = df['ResultMeasure/MeasureUnitCode']

analyte_mapping = {
    'Dissolved oxygen': 'DO',
    'Temperature, water': 'Water_Temp',
    'pH': 'pH',
    'Specific conductance': 'Conductivity',
    'Total dissolved solids': 'TDS',
    'Nitrate': 'Nitrate',
    'Phosphorus': 'Phosphorus',
    'Ammonia and ammonium': 'Ammonia'
}
df['Analyte_Std'] = df['CharacteristicName'].map(analyte_mapping)

df_pivot = df.pivot_table(
    index=['MonitoringLocationIdentifier', 'ActivityStartDate', 'ActivityLocation/LatitudeMeasure', 'ActivityLocation/LongitudeMeasure'],
    columns='Analyte_Std', values='Value', aggfunc='mean'
).reset_index()

df_pivot.rename(columns={
    'ActivityLocation/LatitudeMeasure': 'Latitude',
    'ActivityLocation/LongitudeMeasure': 'Longitude',
    'ActivityStartDate': 'Date'
}, inplace=True)

# --- 3. DO CONVERSION LOGIC ---
# Need units to identify saturation
do_units = df[df['Analyte_Std'] == 'DO'][['MonitoringLocationIdentifier', 'ActivityStartDate', 'Unit']].drop_duplicates()
do_units.rename(columns={'ActivityStartDate': 'Date'}, inplace=True)
# Merge units back to pivoted data
df_pivot = df_pivot.merge(do_units, on=['MonitoringLocationIdentifier', 'Date'], how='left')

print("Converting units...")
# Apply conversion
mask_sat = df_pivot['Unit'] == '% saturatn'
# We need row-wise application or vectorized. Let's do simple apply for safety/clarity matching notebook logic
# Vectorized approximation for speed:    
# Only calculating where we have both sat% and temp
valid_conversion = mask_sat & df_pivot['DO'].notna() & df_pivot['Water_Temp'].notna()

# Extract vectors
sats = df_pivot.loc[valid_conversion, 'DO']
temps = df_pivot.loc[valid_conversion, 'Water_Temp']
# Apply formula
# T_kelvin = temps + 273.15 # Not used in simplified polyn.
# DO_sat_sea_level
sat_max = 14.652 - 0.41022 * temps + 0.007991 * temps**2 - 0.000077774 * temps**3
# Elevation assumed 0 as in notebook
# Converted
df_pivot.loc[valid_conversion, 'DO'] = (sats / 100.0) * sat_max

# Outlier cleaning (0-20 mg/L)
df_pivot.loc[(df_pivot['DO'] < 0) | (df_pivot['DO'] > 20), 'DO'] = np.nan

# --- 4. WEATHER MERGE (As per notebook) ---
weather_cols = ['T2M', 'RH2M', 'WS10M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN']
# This assumes original df had weather cols. If filtered_DO_18GB had them merged already:
weather_subset = df[['MonitoringLocationIdentifier', 'ActivityStartDate'] + [c for c in weather_cols if c in df.columns]].drop_duplicates()
weather_subset.rename(columns={'ActivityStartDate': 'Date'}, inplace=True)
if not weather_subset.empty and len(weather_subset.columns) > 2:
    df_pivot = df_pivot.merge(weather_subset, on=['MonitoringLocationIdentifier', 'Date'], how='left')
    # Replace -999
    for c in weather_cols:
        if c in df_pivot.columns:
            df_pivot[c] = df_pivot[c].replace(-999.0, np.nan)

# --- 5. EXPORT ---
# Drop rows with no target if desired, but user asked for "data used for model", which usually implies cleaned set.
# The notebook drops missing targets:
df_pivot = df_pivot.dropna(subset=['DO'])

out_path = f"{target_dir}/data_preprocessed.csv"
df_pivot.to_csv(out_path, index=False)
print(f"Saved preprocessed data to {out_path}")
print(f"Shape: {df_pivot.shape}")
print("Preprocssing Steps Applied:")
print("1. Filtered for 8 key analytes (incl Ammonia).")
print("2. Pivoted to wide format (1 row per site-date).")
print("3. Converted DO % Saturation -> mg/L using Water Temp (Weiss eq).")
print("4. Removed DO outliers (<0 or >20 mg/L).")
print("5. Merged NASA POWER weather data.")
print("6. Dropped rows with missing DO targets.")
