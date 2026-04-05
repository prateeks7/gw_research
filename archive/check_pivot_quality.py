"""
Quick diagnostic: Check the actual pivoted data that was used for training
This will help us understand what went wrong
"""
import pandas as pd
import numpy as np

print("="*80)
print("CHECKING PIVOTED DATA QUALITY")
print("="*80)

# We need to check what the notebook actually created
# Let's simulate the pivoting process on a small sample

print("\n1. Loading and pivoting sample data...")
df_sample = pd.read_csv('filtered_DO_18GB.csv', nrows=100000, low_memory=False)

# Filter for key analytes
KEY_ANALYTES = [
    'Dissolved oxygen',
    'Temperature, water',
    'pH',
    'Specific conductance',
    'Total dissolved solids',
    'Nitrate',
    'Phosphorus'
]

df_filtered = df_sample[df_sample['CharacteristicName'].isin(KEY_ANALYTES)]
print(f"   Filtered rows: {len(df_filtered):,}")

# Prepare for pivoting
df_filtered['ActivityStartDate'] = pd.to_datetime(df_filtered['ActivityStartDate'])
df_filtered['Value'] = pd.to_numeric(df_filtered['ResultMeasureValue'], errors='coerce')

# Map analytes
analyte_mapping = {
    'Dissolved oxygen': 'DO',
    'Temperature, water': 'Water_Temp',
    'pH': 'pH',
    'Specific conductance': 'Conductivity',
    'Total dissolved solids': 'TDS',
    'Nitrate': 'Nitrate',
    'Phosphorus': 'Phosphorus'
}
df_filtered['Analyte_Std'] = df_filtered['CharacteristicName'].map(analyte_mapping)

# Pivot
print("\n2. Pivoting data...")
df_pivot = df_filtered.pivot_table(
    index=['MonitoringLocationIdentifier', 'ActivityStartDate'],
    columns='Analyte_Std',
    values='Value',
    aggfunc='mean'
).reset_index()

print(f"   Pivoted shape: {df_pivot.shape}")
print(f"   Rows: {len(df_pivot):,}")
print(f"   Columns: {len(df_pivot.columns)}")

print("\n3. Checking DO column:")
print("="*80)
if 'DO' in df_pivot.columns:
    do_col = df_pivot['DO']
    print(f"   Non-null DO values: {do_col.notna().sum():,}")
    print(f"   DO Statistics:")
    print(f"     Mean: {do_col.mean():.2f}")
    print(f"     Median: {do_col.median():.2f}")
    print(f"     Std: {do_col.std():.2f}")
    print(f"     Min: {do_col.min():.2f}")
    print(f"     Max: {do_col.max():.2f}")
    
    # Check for extreme values
    extreme = do_col[do_col > 50]
    if len(extreme) > 0:
        print(f"\n   ⚠️  WARNING: {len(extreme)} DO values > 50 mg/L detected!")
        print(f"     These are likely saturation % values not converted!")
        print(f"     Examples: {extreme.head(10).tolist()}")

print("\n4. Checking data completeness after pivoting:")
print("="*80)
for col in df_pivot.columns:
    if col not in ['MonitoringLocationIdentifier', 'ActivityStartDate']:
        non_null = df_pivot[col].notna().sum()
        pct = (non_null / len(df_pivot)) * 100
        print(f"   {col:<20} {non_null:>8,} ({pct:>5.1f}%)")

print("\n5. Rows with DO and at least one other analyte:")
print("="*80)
has_do = df_pivot['DO'].notna()
other_cols = [c for c in df_pivot.columns if c not in ['MonitoringLocationIdentifier', 'ActivityStartDate', 'DO']]
has_other = df_pivot[other_cols].notna().any(axis=1)
both = has_do & has_other
print(f"   Rows with DO: {has_do.sum():,}")
print(f"   Rows with DO + at least 1 other analyte: {both.sum():,}")
print(f"   Percentage: {(both.sum() / has_do.sum()) * 100:.1f}%")

print("\n6. Average number of non-null analytes per row (excluding DO):")
print("="*80)
non_null_counts = df_pivot[other_cols].notna().sum(axis=1)
print(f"   Mean: {non_null_counts.mean():.2f}")
print(f"   Median: {non_null_counts.median():.1f}")
print(f"   Min: {non_null_counts.min()}")
print(f"   Max: {non_null_counts.max()}")

print("\n" + "="*80)
print("DIAGNOSIS: The issue is likely:")
print("1. DO saturation % values (50-127%) mixed with mg/L values")
print("2. Very sparse data after pivoting (most rows have few analytes)")
print("3. This causes extreme imputation errors")
print("="*80)
