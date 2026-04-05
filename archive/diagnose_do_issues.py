"""
Diagnostic script to identify the data quality issues
"""
import pandas as pd
import numpy as np

print("="*80)
print("DIAGNOSING DATA QUALITY ISSUES")
print("="*80)

# Load a sample to check DO values
print("\n1. Loading sample data...")
df_sample = pd.read_csv('filtered_DO_18GB.csv', nrows=500000, low_memory=False)

# Filter for DO only
do_data = df_sample[df_sample['CharacteristicName'].str.contains('Dissolved oxygen', case=False, na=False)]
print(f"   DO measurements in sample: {len(do_data):,}")

# Convert to numeric
do_data['Value'] = pd.to_numeric(do_data['ResultMeasureValue'], errors='coerce')

print("\n2. DO Value Statistics:")
print("="*80)
print(f"   Count: {do_data['Value'].count():,}")
print(f"   Mean: {do_data['Value'].mean():.2f}")
print(f"   Median: {do_data['Value'].median():.2f}")
print(f"   Std: {do_data['Value'].std():.2f}")
print(f"   Min: {do_data['Value'].min():.2f}")
print(f"   Max: {do_data['Value'].max():.2f}")

print("\n3. DO Value Distribution (Percentiles):")
print("="*80)
for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
    val = do_data['Value'].quantile(p/100)
    print(f"   {p}th percentile: {val:.2f}")

print("\n4. Checking for Outliers:")
print("="*80)
# Reasonable DO range is 0-20 mg/L
outliers_high = do_data[do_data['Value'] > 20]
outliers_negative = do_data[do_data['Value'] < 0]
print(f"   Values > 20 mg/L: {len(outliers_high):,}")
if len(outliers_high) > 0:
    print(f"     Max outlier: {outliers_high['Value'].max():.2f}")
    print(f"     Examples: {outliers_high['Value'].head(10).tolist()}")

print(f"   Negative values: {len(outliers_negative):,}")
if len(outliers_negative) > 0:
    print(f"     Examples: {outliers_negative['Value'].head(10).tolist()}")

print("\n5. Unit Analysis:")
print("="*80)
unit_stats = do_data.groupby('ResultMeasure/MeasureUnitCode')['Value'].agg(['count', 'mean', 'min', 'max'])
print(unit_stats)

print("\n6. Checking for Unit Mixing Issues:")
print("="*80)
# mg/L should be 0-20, % saturation should be 0-200
for unit in do_data['ResultMeasure/MeasureUnitCode'].unique():
    unit_data = do_data[do_data['ResultMeasure/MeasureUnitCode'] == unit]['Value']
    print(f"\n   {unit}:")
    print(f"     Count: {len(unit_data):,}")
    print(f"     Range: {unit_data.min():.2f} - {unit_data.max():.2f}")
    print(f"     Mean: {unit_data.mean():.2f}")
    
    # Check if values are in wrong unit
    if unit == 'mg/l' and unit_data.max() > 100:
        print(f"     ⚠️  WARNING: mg/L values > 100 detected! Possible unit mixing.")
    if unit == '% saturatn' and unit_data.max() > 500:
        print(f"     ⚠️  WARNING: Saturation % > 500 detected! Possible errors.")

print("\n" + "="*80)
print("DIAGNOSIS COMPLETE")
print("="*80)
