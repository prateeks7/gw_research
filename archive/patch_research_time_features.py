
import nbformat as nbf
import pandas as pd

nb_path = "DO_prediction_RESEARCH_TEMPORAL.ipynb"

with open(nb_path, 'r') as f:
    nb = nbf.read(f, as_version=4)

# We want to insert Feature Engineering after the "Data Loading" cell.
# Look for the cell that prints "Loaded {len(df):,} rows."
trigger_source = "print(f\"Loaded {len(df):,} rows.\")"

# The code to insert (Direct copy from Baseline logic)
feature_engineering_code = """
# --- FEATURE ENGINEERING (Replicating Baseline) ---
print("Generating Time Features...")
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['DayOfYear'] = df['Date'].dt.dayofyear
# Season: Winter=0, Spring=1, Summer=2, Fall=3
df['Season'] = df['Month'].apply(lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3)
# Cyclical Features
df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)

# Ensure no leakage: These are purely deterministic from the calendar.
print("✓ Time Features Added: Year, Month, DayOfYear, Season, Month_sin, Month_cos")
"""

new_cells = []
inserted = False

for cell in nb.cells:
    new_cells.append(cell)
    # Check if this is the loading cell
    if cell.cell_type == 'code' and trigger_source in cell.source and not inserted:
        # Create new cell
        fe_cell = nbf.v4.new_code_cell(feature_engineering_code)
        new_cells.append(fe_cell)
        inserted = True

if inserted:
    nb.cells = new_cells
    with open(nb_path, 'w') as f:
        nbf.write(nb, f)
    print("Successfully injected Time Feature Engineering into notebook.")
else:
    print("Error: Could not find insertion point/cell.")
