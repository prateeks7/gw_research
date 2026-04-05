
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

target_dir = "data/XGBoost_all_analytes"
os.makedirs(target_dir, exist_ok=True)

# 1. LOAD DATA (ALL ANALYTES)
print("Loading raw data (ALL analytes)...")
chunk_size = 500000
chunks = []
FILE_PATH = 'filtered_DO_18GB.csv'

# Optimization: Pre-scan to find relevant analytes? 
# No, let's load everything but filter out extremely rare stuff to save RAM during pivot.
# We will keep any analyte that appears at least 500 times.

analyte_counts = {}

try:
    # Pass 1: Count analytes (optional but recommended for massive data)
    # Actually, let's just load and filter later to be faster if RAM allows.
    for i, chunk in enumerate(pd.read_csv(FILE_PATH, chunksize=chunk_size, low_memory=False)):
        # We need to keep columns: Site, Date, Lat, Lon, CharacteristicName, ResultMeasureValue, Unit
        # We keep ALL rows initially.
        chunks.append(chunk)
        if i % 10 == 0:
            print(f"  Processed {i} chunks...")
            
    df = pd.concat(chunks, ignore_index=True)
    print(f"Loaded {len(df):,} rows.")

except FileNotFoundError:
    print(f"Error: {FILE_PATH} not found.")
    exit(1)

# 2. FILTER RARE ANALYTES (Safety Valve)
# If we pivot 10,000 unique strings, we die. 
# Let's see top 200 analytes.
top_analytes = df['CharacteristicName'].value_counts().head(200).index.tolist()
print(f"Keeping top 200 analytes. Top 5: {top_analytes[:5]}")
df = df[df['CharacteristicName'].isin(top_analytes)].copy()

# 3. PREPROCESSING
print("Preprocessing...")
df['ActivityStartDate'] = pd.to_datetime(df['ActivityStartDate'])
df['Value'] = pd.to_numeric(df['ResultMeasureValue'], errors='coerce')
df['Unit'] = df['ResultMeasure/MeasureUnitCode']

# Standardize names for known Criticals, keep others as is
name_map = {
    'Dissolved oxygen': 'DO',
    'Temperature, water': 'Water_Temp',
    'pH': 'pH',
    'Specific conductance': 'Conductivity',
    'Total dissolved solids': 'TDS',
    'Nitrate': 'Nitrate',
    'Phosphorus': 'Phosphorus',
    'Ammonia and ammonium': 'Ammonia',
    'Depth to water level below land surface': 'Depth_To_Water'
}
# Apply map, if not found use original name
df['Analyte_Std'] = df['CharacteristicName'].map(lambda x: name_map.get(x, x))

# 4. PIVOT
print("Pivoting (this may be heavy)...")
# Depending on duplicate handling, 'mean' is safe.
df_pivot = df.pivot_table(
    index=['MonitoringLocationIdentifier', 'ActivityStartDate', 'ActivityLocation/LatitudeMeasure', 'ActivityLocation/LongitudeMeasure'],
    columns='Analyte_Std', 
    values='Value', 
    aggfunc='mean'
).reset_index()

df_pivot.rename(columns={
    'ActivityLocation/LatitudeMeasure': 'Latitude',
    'ActivityLocation/LongitudeMeasure': 'Longitude',
    'ActivityStartDate': 'Date'
}, inplace=True)

# 5. DO CONVERSION
# Re-extract units for DO specifically to handle saturation
do_rows = df[df['Analyte_Std'] == 'DO'][['MonitoringLocationIdentifier', 'ActivityStartDate', 'Unit']]
do_rows.rename(columns={'ActivityStartDate': 'Date'}, inplace=True)
# Deduplicate (take first unit found if multiple? Usually consistent)
do_rows = do_rows.drop_duplicates(subset=['MonitoringLocationIdentifier', 'Date'])

df_pivot = df_pivot.merge(do_rows, on=['MonitoringLocationIdentifier', 'Date'], how='left')

print("Converting DO units...")
# Logic: If Unit is % saturation, and we have Temp, convert.
# If val > 20 and looks like % (e.g. 90, 100), assume %? No, stay strict.
mask_sat = df_pivot['Unit'].astype(str).str.contains('satur', case=False, na=False)
valid_conv = mask_sat & df_pivot['DO'].notna() & df_pivot['Water_Temp'].notna()

if valid_conv.sum() > 0:
    sats = df_pivot.loc[valid_conv, 'DO']
    temps = df_pivot.loc[valid_conv, 'Water_Temp']
    sat_max = 14.652 - 0.41022 * temps + 0.007991 * temps**2 - 0.000077774 * temps**3
    df_pivot.loc[valid_conv, 'DO'] = (sats / 100.0) * sat_max

# Outliers
df_pivot.loc[(df_pivot['DO'] < 0) | (df_pivot['DO'] > 20), 'DO'] = np.nan

# 6. WEATHER MERGE
# If weather columns are already in df (often they are repeated rows), extracting them.
# The previous script assumed they were columns in the csv.
weather_cols = ['T2M', 'RH2M', 'WS10M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN']
# Check if they exist in source
existing_weather = [c for c in weather_cols if c in df.columns]
if existing_weather:
    w_df = df[['MonitoringLocationIdentifier', 'ActivityStartDate'] + existing_weather].drop_duplicates()
    w_df.rename(columns={'ActivityStartDate': 'Date'}, inplace=True)
    df_pivot = df_pivot.merge(w_df, on=['MonitoringLocationIdentifier', 'Date'], how='left')

# Drop rows with no DO? 
# Usually yes for training data.
df_pivot = df_pivot.dropna(subset=['DO'])

out_file = f"{target_dir}/data_preprocessed_all_analytes.csv"
df_pivot.to_csv(out_file, index=False)
print(f"Saved: {out_file}")
print(f"Shape: {df_pivot.shape}")
print(f"Columns: {list(df_pivot.columns)}")
