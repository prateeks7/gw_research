"""
Fix XGBoost API compatibility issue
"""
import json

# Read the notebook
with open('DO_prediction_XGBoost_with_conversion.ipynb', 'r') as f:
    notebook = json.load(f)

# Find and fix the XGBoost training cell
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code' and 'source' in cell:
        source_text = ''.join(cell['source'])
        if 'xgb_model.fit(' in source_text and 'eval_metric=' in source_text:
            print(f"Found XGBoost training cell at index {i}")
            # Fix the API call
            cell['source'] = [
                "print('Training XGBoost...')\n",
                "\n",
                "xgb_model = xgb.XGBRegressor(\n",
                "    objective='reg:squarederror',\n",
                "    eval_metric='rmse',  # Move eval_metric here\n",
                "    max_depth=7,\n",
                "    learning_rate=0.05,\n",
                "    n_estimators=500,\n",
                "    subsample=0.8,\n",
                "    colsample_bytree=0.8,\n",
                "    min_child_weight=3,\n",
                "    gamma=0.1,\n",
                "    random_state=RANDOM_STATE,\n",
                "    n_jobs=-1,\n",
                "    tree_method='hist',\n",
                "    enable_categorical=False,\n",
                "    early_stopping_rounds=50  # Move early stopping here too\n",
                ")\n",
                "\n",
                "xgb_model.fit(\n",
                "    X_train, y_train,\n",
                "    eval_set=[(X_train, y_train), (X_test, y_test)],\n",
                "    verbose=False\n",
                ")\n",
                "\n",
                "print(f'✓ Training complete')\n",
                "print(f'Best iteration: {xgb_model.best_iteration}')"
            ]
            print("Fixed XGBoost API call")
            break

# Write the updated notebook
with open('DO_prediction_XGBoost_with_conversion.ipynb', 'w') as f:
    json.dump(notebook, f, indent=1)

print("\n✓ Notebook updated successfully!")
print("XGBoost parameters moved to constructor (compatible with newer API)")
