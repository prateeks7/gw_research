"""
Explore the dataset to identify available analytes and their coverage
"""
import pandas as pd
import numpy as np

print("="*80)
print("DATASET EXPLORATION - Identifying Available Analytes")
print("="*80)

# Load a large sample to get representative analyte distribution
print("\n1. Loading sample data (500,000 rows)...")
df_sample = pd.read_csv('filtered_DO_18GB.csv', nrows=500000)
print(f"   ✓ Loaded {len(df_sample):,} rows")

# Analyze unique analytes
print("\n2. Analyzing available analytes...")
analyte_counts = df_sample['CharacteristicName'].value_counts()
print(f"   Total unique analytes: {len(analyte_counts)}")

# Get top analytes by frequency
print("\n3. Top 30 Most Common Analytes:")
print("="*80)
print(f"{'Analyte':<50} {'Count':<15} {'% of Sample':<15}")
print("-"*80)
for analyte, count in analyte_counts.head(30).items():
    pct = (count / len(df_sample)) * 100
    print(f"{analyte:<50} {count:<15,} {pct:<15.2f}%")

# Check for key water quality parameters
print("\n4. Checking for Key Water Quality Parameters:")
print("="*80)
key_params = [
    'Dissolved oxygen',
    'Temperature',
    'pH',
    'Nitrate',
    'Nitrite',
    'Phosphorus',
    'Turbidity',
    'Conductivity',
    'Specific conductance',
    'Chlorophyll',
    'Salinity',
    'Ammonia',
    'Total dissolved solids'
]

for param in key_params:
    matches = df_sample[df_sample['CharacteristicName'].str.contains(param, case=False, na=False)]
    if len(matches) > 0:
        unique_names = matches['CharacteristicName'].unique()
        print(f"\n✓ {param}:")
        for name in unique_names[:5]:  # Show first 5 variations
            count = (df_sample['CharacteristicName'] == name).sum()
            print(f"  - {name}: {count:,} measurements")
    else:
        print(f"\n✗ {param}: Not found")

# Check DO units
print("\n5. Dissolved Oxygen Unit Analysis:")
print("="*80)
do_data = df_sample[df_sample['CharacteristicName'].str.contains('Dissolved oxygen', case=False, na=False)]
if len(do_data) > 0:
    print(f"Total DO measurements: {len(do_data):,}")
    print("\nUnits distribution:")
    unit_counts = do_data['ResultMeasure/MeasureUnitCode'].value_counts()
    for unit, count in unit_counts.items():
        pct = (count / len(do_data)) * 100
        print(f"  {unit}: {count:,} ({pct:.1f}%)")
    
    # Check for saturation
    do_sat = do_data[do_data['CharacteristicName'].str.contains('saturation', case=False, na=False)]
    print(f"\nDO Saturation measurements: {len(do_sat):,}")
    if len(do_sat) > 0:
        print("  Units:", do_sat['ResultMeasure/MeasureUnitCode'].value_counts().to_dict())

# Analyze data completeness by site
print("\n6. Data Completeness Analysis:")
print("="*80)
unique_sites = df_sample['MonitoringLocationIdentifier'].nunique()
print(f"Unique sites in sample: {unique_sites:,}")

# Check how many sites have multiple analytes
site_analyte_counts = df_sample.groupby('MonitoringLocationIdentifier')['CharacteristicName'].nunique()
print(f"\nAnalytes per site (statistics):")
print(f"  Mean: {site_analyte_counts.mean():.1f}")
print(f"  Median: {site_analyte_counts.median():.1f}")
print(f"  Min: {site_analyte_counts.min()}")
print(f"  Max: {site_analyte_counts.max()}")

# Sites with good multi-analyte coverage
good_coverage = site_analyte_counts[site_analyte_counts >= 5]
print(f"\nSites with 5+ different analytes: {len(good_coverage):,} ({len(good_coverage)/unique_sites*100:.1f}%)")

print("\n" + "="*80)
print("EXPLORATION COMPLETE")
print("="*80)
print("\nNext steps:")
print("1. Identify analytes with >10% coverage for use as features")
print("2. Determine unit conversion strategy for DO")
print("3. Design pivoting strategy based on data structure")
