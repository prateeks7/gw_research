import nbformat as nbf
import numpy as np

nb_path = "DO_prediction_RESEARCH.ipynb"

with open(nb_path, 'r') as f:
    nb = nbf.read(f, as_version=4)

target_cell_found = False
new_source = """
# Prepare Features
features = [
    'Water_Temp', 'pH', 'Conductivity', 'TDS', 'Nitrate', 'Phosphorus', # Chem
    'Depth_To_Water', 'Recharge_Potential', 'Geo_Signature', # Hydro-Geo
    'Precip_30d_sum', 'Precip_90d_sum', 'Temp_30d_mean', # Recharge Lags
    'Season_Sin', 'Season_Cos', # Seasonal
    'T2M', 'Lat', 'Lon' # General
]

# Ensure cols exist
features = [f for f in features if f in df_valid.columns]

X = df_valid[features]
y = df_valid['DO']
sites = df_valid['MonitoringLocationIdentifier']

# SPLIT STRATEGY: Standard Site-Based Holdout (Apples-to-Apples with Baseline)
# We randomly select 10% of SITES to hold out completely.
# This tests spatial generalizability to new sites within the same region.

unique_sites = sites.unique()
np.random.seed(RANDOM_STATE)
holdout_site_ids = np.random.choice(unique_sites, size=int(len(unique_sites) * 0.10), replace=False)

holdout_mask = sites.isin(holdout_site_ids)

X_train = X[~holdout_mask]
y_train = y[~holdout_mask]
X_holdout = X[holdout_mask]
y_holdout = y[holdout_mask]

print(f"Total Sites: {len(unique_sites)}")
print(f"Holdout Sites: {len(holdout_site_ids)}")
print(f"Training set: {X_train.shape}, Holdout set: {X_holdout.shape}")

# Define Base Learners
estimators = [
    ('xgb', xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, n_jobs=-1, random_state=RANDOM_STATE)),
    ('lgbm', lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.05, n_jobs=-1, random_state=RANDOM_STATE)),
    ('cat', CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05, verbose=0, random_state=RANDOM_STATE))
]

# Stacking Regressor
stacking_model = StackingRegressor(
    estimators=estimators,
    final_estimator=Ridge(alpha=1.0),
    cv=5, # Internal CV for meta-learner
    n_jobs=-1
)

print("Training Stacking Ensemble (this may take time)...")
stacking_model.fit(X_train, y_train)
print("✓ Training Complete.")
"""

for cell in nb.cells:
    if cell.cell_type == 'code':
        # Look for the cell that had the KMeans split logic
        if "KMeans" in cell.source and "Cluster-Based Holdout" in cell.source:
            cell.source = new_source
            target_cell_found = True
            break

if target_cell_found:
    with open(nb_path, 'w') as f:
        nbf.write(nb, f)
    print("Successfully reverted to Random Site Split in DO_prediction_RESEARCH.ipynb.")
else:
    print("Error: Could not find the Cluster-Based Split cell to update.")
