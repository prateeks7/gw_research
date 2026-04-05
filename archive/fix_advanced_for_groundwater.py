"""
Fix the ADVANCED notebook to remove hour-of-day and photosynthesis features
for groundwater data
"""
import json

# Read the notebook
with open('DO_prediction_ADVANCED.ipynb', 'r') as f:
    notebook = json.load(f)

print("Fixing DO_prediction_ADVANCED.ipynb for groundwater...")

# Find and fix the cyclical temporal features cell
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code' and 'source' in cell:
        source_text = ''.join(cell['source'])
        
        # Fix cyclical temporal features cell
        if 'Hour_sin' in source_text and 'Hour_cos' in source_text:
            print(f"Found cyclical features cell at index {i}")
            cell['source'] = [
                "# Extract temporal components\n",
                "df_pivot['Year'] = df_pivot['Timestamp'].dt.year\n",
                "df_pivot['Month'] = df_pivot['Timestamp'].dt.month\n",
                "df_pivot['Day'] = df_pivot['Timestamp'].dt.day\n",
                "df_pivot['DayOfYear'] = df_pivot['Timestamp'].dt.dayofyear\n",
                "df_pivot['DayOfWeek'] = df_pivot['Timestamp'].dt.dayofweek\n",
                "\n",
                "# CYCLICAL FEATURES - Day of Year (365-day cycle)\n",
                "# Groundwater: No diurnal cycle, but seasonal recharge patterns exist\n",
                "df_pivot['DayOfYear_sin'] = np.sin(2 * np.pi * df_pivot['DayOfYear'] / 365)\n",
                "df_pivot['DayOfYear_cos'] = np.cos(2 * np.pi * df_pivot['DayOfYear'] / 365)\n",
                "\n",
                "# CYCLICAL FEATURES - Month (12-month cycle)\n",
                "df_pivot['Month_sin'] = np.sin(2 * np.pi * df_pivot['Month'] / 12)\n",
                "df_pivot['Month_cos'] = np.cos(2 * np.pi * df_pivot['Month'] / 12)\n",
                "\n",
                "# Season (categorical but with smooth transitions via sin/cos)\n",
                "df_pivot['Season'] = df_pivot['Month'].apply(\n",
                "    lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3\n",
                ")\n",
                "\n",
                "print('✓ Cyclical temporal features created:')\n",
                "print('  - DayOfYear_sin/cos (seasonal recharge cycle)')\n",
                "print('  - Month_sin/cos (monthly patterns)')\n",
                "print('  NOTE: Hour features removed - groundwater has no diurnal cycle')"
            ]
            print("  ✓ Removed Hour_sin/Hour_cos")
        
        # Fix environmental interactions cell
        if 'Is_daylight' in source_text or 'Light_Temp_interaction' in source_text:
            print(f"Found environmental interactions cell at index {i}")
            cell['source'] = [
                "print('Creating environmental interaction features...')\n",
                "\n",
                "# Temperature-based DO saturation (simplified)\n",
                "if 'Water_Temp' in df_pivot.columns:\n",
                "    # DO saturation capacity (mg/L) - simplified formula\n",
                "    df_pivot['DO_saturation_capacity'] = 14.652 - 0.41022 * df_pivot['Water_Temp'] + \\\n",
                "                                          0.007991 * df_pivot['Water_Temp']**2 - \\\n",
                "                                          0.000077774 * df_pivot['Water_Temp']**3\n",
                "    \n",
                "    # DO saturation deficit (how far from saturation)\n",
                "    if 'DO' in df_pivot.columns:\n",
                "        df_pivot['DO_saturation_deficit'] = df_pivot['DO_saturation_capacity'] - df_pivot['DO']\n",
                "        df_pivot['DO_saturation_pct'] = (df_pivot['DO'] / df_pivot['DO_saturation_capacity']) * 100\n",
                "    \n",
                "    # Temperature squared (non-linear effects)\n",
                "    df_pivot['Temp_squared'] = df_pivot['Water_Temp'] ** 2\n",
                "    \n",
                "    print('  ✓ DO saturation features')\n",
                "\n",
                "# Nutrient interactions (eutrophication proxy)\n",
                "if 'Nitrate' in df_pivot.columns and 'Phosphorus' in df_pivot.columns:\n",
                "    df_pivot['Nutrient_load'] = df_pivot['Nitrate'].fillna(0) + df_pivot['Phosphorus'].fillna(0)\n",
                "    print('  ✓ Nutrient load')\n",
                "\n",
                "# Temperature × Nutrient (biological activity)\n",
                "if 'Water_Temp' in df_pivot.columns and 'Nutrient_load' in df_pivot.columns:\n",
                "    df_pivot['Temp_Nutrient_interaction'] = df_pivot['Water_Temp'] * df_pivot['Nutrient_load']\n",
                "    print('  ✓ Temperature-Nutrient interaction')\n",
                "\n",
                "# Conductivity × Temperature (affects DO solubility)\n",
                "if 'Conductivity' in df_pivot.columns and 'Water_Temp' in df_pivot.columns:\n",
                "    df_pivot['Conductivity_Temp'] = df_pivot['Conductivity'] * df_pivot['Water_Temp']\n",
                "    print('  ✓ Conductivity-Temperature interaction')\n",
                "\n",
                "# Solar radiation × Temperature (seasonal recharge patterns)\n",
                "# Note: For groundwater, this captures seasonal patterns, not direct photosynthesis\n",
                "if 'ALLSKY_SFC_SW_DWN' in df_pivot.columns and 'Water_Temp' in df_pivot.columns:\n",
                "    df_pivot['Solar_Temp_interaction'] = df_pivot['ALLSKY_SFC_SW_DWN'] * df_pivot['Water_Temp']\n",
                "    print('  ✓ Solar-Temperature interaction (seasonal recharge proxy)')\n",
                "\n",
                "print('\\n✓ Environmental interactions complete')\n",
                "print('NOTE: Photosynthesis features removed - groundwater has no light-driven DO production')"
            ]
            print("  ✓ Removed Is_daylight and Light_Temp_interaction")
            print("  ✓ Kept Solar_Temp_interaction (reframed as seasonal recharge proxy)")

# Update the title and description
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'markdown' and 'source' in cell:
        source_text = ''.join(cell['source'])
        if 'Advanced DO Prediction - Research-Grade Feature Engineering' in source_text:
            cell['source'] = [
                "# Advanced DO Prediction - Research-Grade Feature Engineering\n",
                "## GROUNDWATER VERSION\n",
                "\n",
                "## Objective\n",
                "Improve Holdout R² from **0.533 → 0.70+** through:\n",
                "1. **Cyclical temporal features** (seasonal, NOT diurnal)\n",
                "2. **Lagged features & persistence** (water chemistry memory)\n",
                "3. **Environmental interactions** (geochemical, NOT photosynthetic)\n",
                "4. **Bayesian hyperparameter optimization** (minimize generalization gap)\n",
                "5. **Comprehensive residual analysis** (identify failure modes)\n",
                "\n",
                "**Current Performance**: Test R² = 0.617, Holdout R² = 0.533\n",
                "\n",
                "**Groundwater Adaptations**:\n",
                "- ❌ Removed hour-of-day features (no diurnal cycle)\n",
                "- ❌ Removed photosynthesis features (no light underground)\n",
                "- ✅ Kept seasonal features (recharge patterns)\n",
                "- ✅ Kept weather features (affect recharge)\n",
                "\n",
                "---"
            ]
            print(f"  ✓ Updated title to indicate GROUNDWATER VERSION")
            break

# Write the updated notebook
with open('DO_prediction_ADVANCED.ipynb', 'w') as f:
    json.dump(notebook, f, indent=1)

print("\n✓ DO_prediction_ADVANCED.ipynb updated for groundwater!")
print("\nChanges made:")
print("  1. Removed Hour, Hour_sin, Hour_cos")
print("  2. Removed Is_daylight, Light_Temp_interaction")
print("  3. Kept Solar_Temp_interaction (reframed as seasonal proxy)")
print("  4. Updated title to 'GROUNDWATER VERSION'")
print("  5. Added notes explaining groundwater-specific adaptations")
