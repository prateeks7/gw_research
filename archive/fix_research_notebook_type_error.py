import nbformat as nbf

nb_path = "DO_prediction_RESEARCH.ipynb"

with open(nb_path, 'r') as f:
    nb = nbf.read(f, as_version=4)

target_cell_found = False
new_source = """# --- UNIT NORMALIZATION LOGIC ---

# 1. Standardize Characteristic Names
# Map various depth strings to a single canonical ID
def standardize_analyte(name):
    if 'Dissolved oxygen' in name: return 'DO'
    if 'Depth' in name: return 'Depth_To_Water' # Catch-all for depth
    if 'Temperature' in name: return 'Water_Temp'
    if 'pH' in name: return 'pH'
    if 'conductance' in name: return 'Conductivity'
    if 'solids' in name: return 'TDS'
    if 'Nitrate' in name: return 'Nitrate'
    if 'Phosphorus' in name: return 'Phosphorus'
    if 'Ammonia' in name: return 'Ammonia'  # <--- ADD THIS
    return None

df['Analyte_Std'] = df['CharacteristicName'].apply(standardize_analyte)
df = df.dropna(subset=['Analyte_Std'])

# CRITICAL FIX: Coerce values to numeric BEFORE math operations
# The CSV often loads 'ResultMeasureValue' as object (mixed strings/numbers)
df['ResultMeasureValue'] = pd.to_numeric(df['ResultMeasureValue'], errors='coerce')

# 2. Normalize Depth Units
# We need to look at 'ResultMeasure/MeasureUnitCode' and convert ft -> m
# This is critical. 100 ft != 100 m.

# Identify depth rows
depth_mask = df['Analyte_Std'] == 'Depth_To_Water'

# Convert feet to meters
ft_mask = depth_mask & (df['ResultMeasure/MeasureUnitCode'].astype(str).str.lower().isin(['ft', 'feet', 'foot']))
df.loc[ft_mask, 'ResultMeasureValue'] = df.loc[ft_mask, 'ResultMeasureValue'] * 0.3048
df.loc[ft_mask, 'ResultMeasure/MeasureUnitCode'] = 'm' # Update unit label

# 3. Standardize DO (Only mg/l, handle saturation separated in old notebooks, 
# but for research grade we strictly want mg/l or converted mg/l. 
# Here we filter first to clean data)
do_mask = df['Analyte_Std'] == 'DO'
# Keep only 'mg/l' units
# Note: Ensure you check case-insensitively if needed, though 'mg/l' is standard
df.loc[do_mask & (df['ResultMeasure/MeasureUnitCode'] != 'mg/l'), 'ResultMeasureValue'] = np.nan
# Filter out non-mg/l (unless we implement the conversion function again. 
# For research purity, we sticking to measured mg/l to avoid assumption errors 
# unless coverage is too low).
# Let's include the conversion function just in case coverage is needed, 
# but PRIORITIZE measured mg/L.

print("Depth units normalized to meters.")"""

for cell in nb.cells:
    if cell.cell_type == 'code':
        if "# --- UNIT NORMALIZATION LOGIC ---" in cell.source:
            cell.source = new_source
            target_cell_found = True
            break

if target_cell_found:
    with open(nb_path, 'w') as f:
        nbf.write(nb, f)
    print("Successfully updated the Unit Normalization Logic cell with numeric coercion fix.")
else:
    print("Error: Could not find the target cell to update.")
