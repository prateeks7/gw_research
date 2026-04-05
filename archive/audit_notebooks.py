"""
Comprehensive Notebook Audit Script
Checks for:
1. Data leakage
2. Logic errors
3. Missing validations
4. Inconsistencies
"""
import json
import re

def audit_notebook(notebook_path):
    """Audit a single notebook for common issues"""
    
    print(f"\n{'='*80}")
    print(f"AUDITING: {notebook_path}")
    print(f"{'='*80}")
    
    with open(notebook_path, 'r') as f:
        notebook = json.load(f)
    
    issues = []
    warnings = []
    good_practices = []
    
    # Extract all code cells
    code_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    all_code = '\n'.join([''.join(cell.get('source', [])) for cell in code_cells])
    
    # Check 1: Data Leakage - Target in features before split
    print("\n1. DATA LEAKAGE CHECKS:")
    print("-" * 80)
    
    # Check if DO is separated before imputation
    if 'y = ' in all_code and 'DO' in all_code:
        if all_code.find('y = ') < all_code.find('imputer'):
            good_practices.append("✓ Target (y) extracted BEFORE imputation")
        else:
            if 'imputer' in all_code:
                issues.append("⚠️  POTENTIAL LEAKAGE: Imputation may occur before target separation")
    
    # Check if DO is in feature columns
    if "feature_cols = [col for col in" in all_code:
        if "+ [target_col]" not in all_code and '+ [\"DO\"]' not in all_code:
            good_practices.append("✓ Target excluded from feature columns")
        else:
            issues.append("❌ LEAKAGE: Target included in features!")
    
    # Check if split happens before preprocessing
    split_pos = all_code.find('train_test_split')
    impute_pos = all_code.find('imputer')
    scale_pos = all_code.find('scaler')
    
    if split_pos > 0:
        if impute_pos > 0 and split_pos < impute_pos:
            good_practices.append("✓ Data split BEFORE imputation (no leakage)")
        elif impute_pos > 0:
            issues.append("❌ LEAKAGE: Imputation before split!")
        
        if scale_pos > 0 and split_pos < scale_pos:
            good_practices.append("✓ Data split BEFORE scaling (no leakage)")
        elif scale_pos > 0:
            issues.append("❌ LEAKAGE: Scaling before split!")
    
    # Check 2: DO Unit Handling
    print("\n2. DO UNIT HANDLING:")
    print("-" * 80)
    
    if 'mg/l' in all_code.lower() or 'saturation' in all_code.lower():
        if "DO_unit == 'mg/l'" in all_code or 'ResultMeasure/MeasureUnitCode' in all_code:
            good_practices.append("✓ DO units are checked/filtered")
        else:
            warnings.append("⚠️  DO units mentioned but no explicit filtering found")
    
    # Check for DO range validation
    if '(df_pivot[\"DO\"] >= 0) & (df_pivot[\"DO\"] <= 20)' in all_code or \
       '(df_pivot[\'DO\'] >= 0) & (df_pivot[\'DO\'] <= 20)' in all_code:
        good_practices.append("✓ DO range validated (0-20 mg/L)")
    elif 'DO' in all_code:
        warnings.append("⚠️  No DO range validation found (should be 0-20 mg/L)")
    
    # Check 3: Index Handling
    print("\n3. INDEX HANDLING:")
    print("-" * 80)
    
    if 'reset_index(drop=True)' in all_code:
        good_practices.append("✓ Indices reset after filtering")
    else:
        warnings.append("⚠️  No index reset found - may cause alignment issues")
    
    # Check 4: Missing Value Handling
    print("\n4. MISSING VALUE HANDLING:")
    print("-" * 80)
    
    if 'dropna(axis=1, how=\"all\")' in all_code or "dropna(axis=1, how='all')" in all_code:
        good_practices.append("✓ All-NaN columns dropped before imputation")
    elif 'KNNImputer' in all_code or 'imputer' in all_code:
        warnings.append("⚠️  Imputation without dropping all-NaN columns (may cause errors)")
    
    # Check 5: Site-based splitting
    print("\n5. SITE-BASED SPLITTING:")
    print("-" * 80)
    
    if 'sites.isin(' in all_code or 'MonitoringLocationIdentifier' in all_code:
        good_practices.append("✓ Site-based splitting implemented")
    else:
        warnings.append("⚠️  No site-based splitting found (spatial validation missing)")
    
    # Check for site overlap verification
    if 'overlap' in all_code.lower() or 'intersection' in all_code:
        good_practices.append("✓ Site overlap verification present")
    
    # Check 6: XGBoost API compatibility
    print("\n6. XGBOOST API:")
    print("-" * 80)
    
    if 'xgb.XGBRegressor' in all_code:
        # Check if eval_metric is in constructor
        if 'eval_metric=' in all_code:
            # Find if it's in constructor or fit()
            xgb_constructor = re.search(r'xgb\.XGBRegressor\((.*?)\)', all_code, re.DOTALL)
            if xgb_constructor and 'eval_metric' in xgb_constructor.group(1):
                good_practices.append("✓ eval_metric in XGBRegressor constructor (correct API)")
            else:
                fit_call = re.search(r'\.fit\((.*?)\)', all_code, re.DOTALL)
                if fit_call and 'eval_metric' in fit_call.group(1):
                    issues.append("❌ eval_metric in fit() - should be in constructor!")
    
    # Check 7: Lagged Features (for advanced notebook)
    print("\n7. LAGGED FEATURES (if applicable):")
    print("-" * 80)
    
    if 'lag' in all_code or 'shift(' in all_code:
        if 'groupby(' in all_code and 'shift(' in all_code:
            good_practices.append("✓ Lagged features created with groupby (site-specific)")
        else:
            warnings.append("⚠️  Lagged features without groupby may leak across sites")
        
        if 'sort_values' in all_code:
            good_practices.append("✓ Data sorted before creating lags")
        else:
            warnings.append("⚠️  Data not sorted before lagging (may be incorrect)")
    
    # Print Results
    print("\n" + "="*80)
    print("AUDIT RESULTS")
    print("="*80)
    
    if issues:
        print(f"\n❌ CRITICAL ISSUES FOUND ({len(issues)}):")
        for issue in issues:
            print(f"  {issue}")
    else:
        print("\n✓ No critical issues found!")
    
    if warnings:
        print(f"\n⚠️  WARNINGS ({len(warnings)}):")
        for warning in warnings:
            print(f"  {warning}")
    
    if good_practices:
        print(f"\n✓ GOOD PRACTICES ({len(good_practices)}):")
        for practice in good_practices:
            print(f"  {practice}")
    
    return {
        'issues': issues,
        'warnings': warnings,
        'good_practices': good_practices
    }

# Audit all notebooks
notebooks = [
    'DO_prediction_FIXED.ipynb',
    'DO_prediction_XGBoost_with_conversion.ipynb',
    'DO_prediction_ADVANCED.ipynb'
]

all_results = {}
for nb in notebooks:
    try:
        results = audit_notebook(nb)
        all_results[nb] = results
    except Exception as e:
        print(f"\n❌ Error auditing {nb}: {e}")

# Summary
print("\n\n" + "="*80)
print("OVERALL SUMMARY")
print("="*80)

for nb, results in all_results.items():
    print(f"\n{nb}:")
    print(f"  Critical Issues: {len(results['issues'])}")
    print(f"  Warnings: {len(results['warnings'])}")
    print(f"  Good Practices: {len(results['good_practices'])}")
