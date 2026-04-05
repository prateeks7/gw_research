
import json
import os

notebook_path = '/Users/prateeksharma/Documents/New Research 2026/DO_prediction_ADVANCED.ipynb'

def fix_notebook_leakage_2():
    if not os.path.exists(notebook_path):
        print(f"Error: {notebook_path} not found.")
        return

    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    changed = False
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'code':
            source = "".join(cell.get('source', []))
            
            # Identify the cell with the loop over lag_features
            if "for feature in lag_features:" in source and "df_pivot[f'{feature}_rolling3']" in source:
                print("Found lag feature generation cell.")
                
                # Original block we want to replace
                # Note: Exact whitespace matching is key
                old_rolling = """        # Rolling averages (simulate 6-hour, 24-hour windows with available data)
        # Since we don't have hourly data, use 3-measurement and 7-measurement windows
        df_pivot[f'{feature}_rolling3'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean()
        )
        df_pivot[f'{feature}_rolling7'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].transform(
            lambda x: x.rolling(window=7, min_periods=1).mean()
        )
        
        # Rate of change (delta from previous measurement)
        df_pivot[f'{feature}_delta'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].diff()"""

                # New block with leakage protection for DO
                new_rolling = """        # Rolling averages (simulate 6-hour, 24-hour windows with available data)
        # GAP FILLED: LEAKAGE REMOVED - For DO, use shifted data to avoid including current target
        df_pivot[f'{feature}_rolling3'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].transform(
            lambda x: (x.shift(1) if feature == 'DO' else x).rolling(window=3, min_periods=1).mean()
        )
        df_pivot[f'{feature}_rolling7'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].transform(
            lambda x: (x.shift(1) if feature == 'DO' else x).rolling(window=7, min_periods=1).mean()
        )
        
        # Rate of change (delta from previous measurement)
        if feature == 'DO':
            # For DO, use diff of lags: (t-1) - (t-2)
            df_pivot[f'{feature}_delta'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].transform(
                lambda x: x.shift(1).diff()
            )
        else:
            df_pivot[f'{feature}_delta'] = df_pivot.groupby('MonitoringLocationIdentifier')[feature].diff()"""
                
                if old_rolling in source:
                    new_source = source.replace(old_rolling, new_rolling)
                    cell['source'] = new_source.splitlines(keepends=True)
                    changed = True
                    print("Fixed rolling/delta leakage.")
                else:
                    print("Could not match the rolling/delta code block exactly.")
                    # Fallback: Try a looser match if indentation differs slightly? 
                    # Or print what we see to debug if needed.
                    # For now, let's assume the view_file output was accurate.

    if changed:
        with open(notebook_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1)
        print("Notebook saved.")
    else:
        print("No changes made. Please verify file content matches expected string.")

if __name__ == "__main__":
    fix_notebook_leakage_2()
