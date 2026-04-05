import pandas as pd

try:
    df = pd.read_csv('data/XGBoost_with_conversion/data_preprocessed_all_analytes.csv')
except FileNotFoundError:
    df = pd.read_csv('data/XGBoost_with_conversion/data_preprocessed.csv')

print("Loaded Data Shape:", df.shape)

# Assuming columns contain DO and other analytes
analytes = ['DO', 'Water_Temp', 'pH', 'Conductivity', 'TDS', 'Nitrate', 'Phosphorus', 'Ammonia']
available_cols = [c for c in analytes if c in df.columns]

# Group by site and count valid observations
site_stats = df.groupby('MonitoringLocationIdentifier')[available_cols].count()

# Total analyte data
site_stats['Total_Analyte_Data'] = site_stats[available_cols].sum(axis=1)

print("\n=== Top 20 sites with MAXIMUM DO data ===")
print(site_stats.sort_values('DO', ascending=False)[['DO']].head(20))

print("\n=== Top 20 sites with MAXIMUM overall analyte data ===")
print(site_stats.sort_values('Total_Analyte_Data', ascending=False)[['Total_Analyte_Data'] + available_cols].head(20))

print("\n=== Top 20 sites with good DO AND good other analyte data ===")
site_stats['DO_Rank'] = site_stats['DO'].rank(ascending=False)
site_stats['Total_Rank'] = site_stats['Total_Analyte_Data'].rank(ascending=False)
site_stats['Combined_Rank'] = site_stats['DO_Rank'] + site_stats['Total_Rank']

print(site_stats.sort_values('Combined_Rank').head(20)[available_cols + ['Total_Analyte_Data']])
