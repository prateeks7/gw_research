import json

notebook_path = '/Users/prateeksharma/Documents/New Research 2026/DO_prediction_Research_forecast_INTEGRATED.ipynb'

def modify_notebook(path):
    with open(path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    modified = False
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            source_code = "".join(cell['source'])
            if "# Define features" in source_code and "feature_cols =" in source_code:
                print("Found target cell.")
                
                new_source = [
                    "# Define features\n",
                    "metadata_cols = ['MonitoringLocationIdentifier', 'Date']\n",
                    "target_col = 'DO'\n",
                    "# Exclude current values of these analytes for forecasting\n",
                    "cols_to_exclude = ['Ammonia', 'Conductivity', 'Nitrate', 'Phosphorus', 'TDS', 'Water_Temp', 'pH']\n",
                    "feature_cols = [col for col in df_pivot.columns if col not in metadata_cols + [target_col] + cols_to_exclude]\n",
                    "\n",
                    "# Extract\n",
                    "y = df_pivot[target_col].copy()\n",
                    "X = df_pivot[feature_cols].copy()\n",
                    "sites = df_pivot['MonitoringLocationIdentifier'].copy()\n",
                    "\n",
                    "# Remove rows where DO is missing\n",
                    "mask = y.notna()\n",
                    "X = X[mask].reset_index(drop=True)\n",
                    "y = y[mask].reset_index(drop=True)\n",
                    "sites = sites[mask].reset_index(drop=True)\n",
                    "\n",
                    "print(f'Data for modeling:')\n",
                    "print(f'  Rows: {len(X):,}')\n",
                    "print(f'  Features: {X.shape[1]}')\n",
                    "print(f'  Sites: {sites.nunique():,}')\n",
                    "\n",
                    "# Check missingness in features\n",
                    "print(f'\\nFeature completeness:')\n",
                    "for col in X.columns:\n",
                    "    pct = (X[col].notna().sum() / len(X)) * 100\n",
                    "    print(f'  {col:<25} {pct:>5.1f}%')"
                ]
                
                cell['source'] = new_source
                modified = True
                break
    
    if modified:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1)
        print(f"Successfully modified {path}")
    else:
        print("Target cell not found.")

if __name__ == "__main__":
    modify_notebook(notebook_path)
