
import nbformat as nbf
import pandas as pd

nb_path = "DO_prediction_RESEARCH_TEMPORAL.ipynb"

with open(nb_path, 'r') as f:
    nb = nbf.read(f, as_version=4)

# We need to find the cell where feature_cols is defined
target_source_snippet = "feature_cols = [c for c in df.columns if c not in metadata_cols]"

new_source = """# Select numeric columns for imputation
# Exclude metadata like Site, Date, Lat, Lon and any string columns (like Unit)
metadata_cols = ['MonitoringLocationIdentifier', 'Date', 'Latitude', 'Longitude', 'Unit']

# Robust numerical selection
feature_cols = df.select_dtypes(include=['float64', 'int64', 'float32', 'int32']).columns.tolist()
feature_cols = [c for c in feature_cols if c not in metadata_cols]

print(f"Features to impute: {feature_cols}")

print("Applying Site-Specific Imputation...")
print("Strategy: Linear Interp -> FFill -> BFill")

# Function to impute per group
def impute_group(group):
    # Sort just in case
    g = group.sort_values('Date')
    # Interpolate numeric features
    # limit_direction='both' handles ends? No, linear only handles between.
    g[feature_cols] = g[feature_cols].interpolate(method='linear', limit_direction='both')
    # FFill remaining
    g[feature_cols] = g[feature_cols].ffill()
    # BFill remaining (for starts)
    g[feature_cols] = g[feature_cols].bfill()
    return g

# Apply (This can be slow on 240k rows / 70k groups, but needed)
# optimizing: reset index after sort
df_imputed = df.groupby('MonitoringLocationIdentifier', group_keys=True).apply(impute_group).reset_index(drop=True)

# Check nulls
nulls_after = df_imputed[feature_cols].isna().sum().sum()
print(f"Null values after site-imputation: {nulls_after}")

# Remaining nulls are sites that have 100% missing for a feature. 
# We fill these with global median (safe fallback)
if nulls_after > 0:
    print("Filling remaining static nulls with global medians...")
    for col in feature_cols:
        # Check if column is effectively empty
        if df_imputed[col].notna().sum() > 0:
            med = df_imputed[col].median()
            df_imputed[col] = df_imputed[col].fillna(med)
        else:
            # If completely empty, fill with 0
            df_imputed[col] = df_imputed[col].fillna(0)

print("✓ Imputation Complete.")
"""

found = False
for cell in nb.cells:
    if cell.cell_type == 'code':
        if target_source_snippet in cell.source:
            cell.source = new_source
            found = True
            break

if found:
    with open(nb_path, 'w') as f:
        nbf.write(nb, f)
    print("Successfully patched feature_cols definition in notebook.")
else:
    print("Error: Could not find target cell to patch.")
