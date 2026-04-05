
import nbformat as nbf

nb_path = "DO_prediction_Research_INTEGRATED.ipynb"

with open(nb_path, 'r') as f:
    nb = nbf.read(f, as_version=4)

# We want to insert Lag Generation after Time Features (Cell 8) but before Feature Definition (Cell 9).
# Look for "## 7. Prepare Data" markdown cell. We insert before that.

target_text = "## 7. Prepare Data"
lag_code = """
# --- INTEGRATED RESEARCH: GENERATE LAG FEATURES ---
# Added by Research Assistant to test "Lags + Baseline" hypothesis.
print("Generating Lag Features...")

# We need to sort by Site and Date to ensure lags are correct
df_pivot = df_pivot.sort_values(['MonitoringLocationIdentifier', 'Date'])

lag_targets = ['DO', 'Water_Temp']
# Check if other key analytes exist in df_pivot
potential_lags = ['pH', 'Conductivity', 'Nitrate', 'Phosphorus']
for p in potential_lags:
    if p in df_pivot.columns:
        lag_targets.append(p)

print(f"Lag Targets: {lag_targets}")

for col in lag_targets:
    # Lag 1 (Previous measurement)
    # Note: These data are irregular. Lag 1 might be yesterday or last month.
    # XGBoost usually handles this well by treating it as "Last known state".
    df_pivot[f'{col}_lag1'] = df_pivot.groupby('MonitoringLocationIdentifier')[col].shift(1)
    df_pivot[f'{col}_lag2'] = df_pivot.groupby('MonitoringLocationIdentifier')[col].shift(2)

print("✓ Lag Features Added")
"""

new_cells = []
inserted = False

for cell in nb.cells:
    if cell.cell_type == 'markdown' and target_text in cell.source and not inserted:
        # Insert code cell
        new_cells.append(nbf.v4.new_code_cell(lag_code))
        inserted = True
    new_cells.append(cell)

if inserted:
    nb.cells = new_cells
    with open(nb_path, 'w') as f:
        nbf.write(nb, f)
    print("Successfully injected Lag Features into Integrated Notebook.")
else:
    print("Error: Could not find insertion point '## 7. Prepare Data'")
