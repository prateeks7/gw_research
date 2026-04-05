
import json
import os

notebook_path = '/Users/prateeksharma/Documents/New Research 2026/DO_prediction_ADVANCED.ipynb'

def fix_notebook():
    if not os.path.exists(notebook_path):
        print(f"Error: {notebook_path} not found.")
        return

    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    changed = False
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'code':
            source = cell.get('source', [])
            new_source = []
            i = 0
            while i < len(source):
                line = source[i]
                # Check for the leakage lines
                if "df_pivot['DO_saturation_deficit'] = df_pivot['DO_saturation_capacity'] - df_pivot['DO']" in line:
                    print("Found leakage code. Fixing...")
                    # We expect the next line to be the pct calculation
                    # We will replace the block
                    
                    # Check if previous line was the if statement 'if 'DO' in df_pivot.columns:'
                    # The `view_file` showed:
                    # if 'DO' in df_pivot.columns:
                    #     ...
                    
                    # Let's simple replace the specific lines we know.
                    
                    # Add comment about fix
                    # We need to construct the new lines respecting the newline characters which usually exist in source list
                    new_source.append("    # FIXED: LEAKAGE REMOVED - Using DO_lag1 instead of DO\n")
                    new_source.append("    if 'DO_lag1' in df_pivot.columns:\n")
                    new_source.append("        df_pivot['DO_saturation_deficit'] = df_pivot['DO_saturation_capacity'] - df_pivot['DO_lag1']\n")
                    new_source.append("        df_pivot['DO_saturation_pct'] = (df_pivot['DO_lag1'] / df_pivot['DO_saturation_capacity']) * 100\n")
                    
                    # Skip the original lines
                    # Original:
                    # if 'DO' in df_pivot.columns:
                    #     df_pivot['DO_saturation_deficit'] = ...
                    #     df_pivot['DO_saturation_pct'] = ...
                    
                    # To be robust, let's look at what we are replacing.
                    # The source list likely has:
                    # [..., "    if 'DO' in df_pivot.columns:\n", "        df_pivot['DO_saturation_deficit'] = ...\n", "        df_pivot['DO_saturation_pct'] = ...\n", ...]
                    
                    # But since I am iterating, I need to be careful not to double add or mess up indices.
                    # Simpler approach: construct a replacement text for the *whole* cell if we match the unique signature.
                    
                    # Let's rewrite the cell source completely if we find the signature.
                    pass
                i += 1
            
            # Re-approach: Join source, replace string, split back
            full_source = "".join(source)
            if "df_pivot['DO_saturation_deficit'] = df_pivot['DO_saturation_capacity'] - df_pivot['DO']" in full_source:
                old_block = """    if 'DO' in df_pivot.columns:
        df_pivot['DO_saturation_deficit'] = df_pivot['DO_saturation_capacity'] - df_pivot['DO']
        df_pivot['DO_saturation_pct'] = (df_pivot['DO'] / df_pivot['DO_saturation_capacity']) * 100"""
                
                new_block = """    # FIXED: LEAKAGE REMOVED - Using DO_lag1 instead of DO
    if 'DO_lag1' in df_pivot.columns:
        df_pivot['DO_saturation_deficit'] = df_pivot['DO_saturation_capacity'] - df_pivot['DO_lag1']
        df_pivot['DO_saturation_pct'] = (df_pivot['DO_lag1'] / df_pivot['DO_saturation_capacity']) * 100"""
                
                if old_block in full_source:
                     new_full_source = full_source.replace(old_block, new_block)
                     # cell['source'] needs to be a list of strings usually, but some formats allow single string.
                     # Best to split keeping newlines
                     # json.dump usually creates list of strings with \n for readability in ipynb
                     
                     # Split keeping \n
                     def split_keep_ends(s):
                         return [line + '\n' for line in s.split('\n')[:-1]] + ([s.split('\n')[-1]] if s.split('\n')[-1] else [])
                     
                     # Simple splitlines(keepends=True)
                     cell['source'] = new_full_source.splitlines(keepends=True)
                     changed = True
                     print("Successfully patched the code.")

    if changed:
        with open(notebook_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1) # ipynb usually indent=1 or 2
        print("Notebook saved.")
    else:
        print("Could not find the exact code block to replace.")

if __name__ == "__main__":
    fix_notebook()
