"""
Banana Problem - Unit 2: Feature Contribution + Recourse Analysis
Dataset: California Housing Dataset (sklearn)
Objective: Perform feature contribution and recourse analysis using SHAP
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Import required libraries
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import shap

print("\n" + "="*80)
print("BANANA PROBLEM - UNIT 2: FEATURE CONTRIBUTION + RECOURSE ANALYSIS")
print("="*80)

# ============================================================================
# TASK 1: Load California Housing Dataset from sklearn
# ============================================================================
print("\n" + "="*80)
print("TASK 1: Loading California Housing Dataset from sklearn")
print("="*80)

housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.Series(housing.target, name='MedHouseVal')

print(f"\n✓ Dataset Shape: {X.shape}")
print(f"✓ Features: {list(X.columns)}")
print(f"\nFeature Statistics:")
print(X.describe())

print(f"\n\nTarget (House Prices) Statistics:")
print(y.describe())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")

# ============================================================================
# TASK 2: Train the Model (Random Forest + XGBoost)
# ============================================================================
print("\n" + "="*80)
print("TASK 2: Training Regression Models")
print("="*80)

# Train Random Forest model
print("\nTraining Random Forest Regressor...")
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# Predictions
y_pred_rf = rf_model.predict(X_test)

# Calculate metrics for RF
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)

print(f"✓ Random Forest Test RMSE: {rmse_rf:.4f}")
print(f"✓ Random Forest Test R²: {r2_rf:.4f}")

# Train XGBoost model
print("\nTraining XGBoost Regressor...")
xgb_model = XGBRegressor(
    n_estimators=100,
    max_depth=10,
    learning_rate=0.1,
    random_state=42,
    verbosity=0
)
xgb_model.fit(X_train, y_train)

# Predictions
y_pred_xgb = xgb_model.predict(X_test)

# Calculate metrics for XGBoost
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
r2_xgb = r2_score(y_test, y_pred_xgb)

print(f"✓ XGBoost Test RMSE: {rmse_xgb:.4f}")
print(f"✓ XGBoost Test R²: {r2_xgb:.4f}")

# Use RF for further analysis
model = rf_model
model_name = "Random Forest"

# ============================================================================
# TASK 3: SHAP Analysis (Feature Contribution)
# ============================================================================
print("\n" + "="*80)
print("TASK 3: SHAP Analysis (Feature Contribution)")
print("="*80)

# Use sample for SHAP analysis (for efficiency)
X_sample = X_test.iloc[:100].copy()
y_sample = y_test.iloc[:100].copy()

print("\nGenerating SHAP explanations...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

print("✓ SHAP explainer created")

# 3a: Global Importance Plot
print("\nGenerating SHAP Bar Plot (Global Importance)...")
plt.figure(figsize=(10, 6))
shap.plots.bar(shap.Explanation(values=shap_values, base_values=explainer.expected_value, data=X_sample))
plt.tight_layout()
plt.savefig('01_shap_bar_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ SHAP Bar Plot saved as '01_shap_bar_plot.png'")

# 3b: Summary Plot (Beeswarm)
print("Generating SHAP Summary Plot (Beeswarm)...")
plt.figure(figsize=(10, 8))
shap.plots.beeswarm(shap.Explanation(values=shap_values, base_values=explainer.expected_value, data=X_sample))
plt.tight_layout()
plt.savefig('02_shap_summary_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ SHAP Summary Plot saved as '02_shap_summary_plot.png'")

# 3c: Waterfall Plot (Local Explanation)
print("Generating SHAP Waterfall Plot (Local Explanation)...")
explanation = shap.Explanation(values=shap_values, base_values=explainer.expected_value, data=X_sample)
plt.figure(figsize=(10, 6))
shap.plots.waterfall(explanation[0])
plt.tight_layout()
plt.savefig('03_shap_waterfall_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ SHAP Waterfall Plot saved as '03_shap_waterfall_plot.png'")

# 3d: Dependence Plot
print("Generating SHAP Dependence Plot...")
plt.figure(figsize=(12, 5))
for i, col in enumerate(['MedInc', 'HouseAge']):
    plt.subplot(1, 2, i+1)
    shap.dependence_plot(col, shap_values, X_sample, show=False)
plt.tight_layout()
plt.savefig('04_shap_dependence_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ SHAP Dependence Plot saved as '04_shap_dependence_plot.png'")

# ============================================================================
# TASK 4 & 5: Counterfactual Explanations & What-If Studies
# ============================================================================
print("\n" + "="*80)
print("TASK 4 & 5: Counterfactual Explanations & What-If Studies")
print("="*80)

# Select a test instance
test_idx = 0
instance_orig = X_test.iloc[test_idx:test_idx+1].copy()
pred_orig = model.predict(instance_orig)[0]

print(f"\n[Original Instance {test_idx}]")
print(f"Features: {dict(instance_orig.iloc[0])}")
print(f"Original Prediction: ${pred_orig*100:.2f}k")

# ============================================================================
# 4a: General Counterfactual - Increase Price
# ============================================================================
print("\n" + "-"*80)
print("4a: COUNTERFACTUAL TO INCREASE PRICE by $0.5k")
print("-"*80)

instance_cf_increase = instance_orig.copy()
# Increase median income (most important feature)
step = 0.05
target_pred = pred_orig + 0.5
while model.predict(instance_cf_increase)[0] < target_pred:
    instance_cf_increase['MedInc'] += step
    if instance_cf_increase['MedInc'].values[0] > 15:
        break

pred_cf_increase = model.predict(instance_cf_increase)[0]

print(f"\nModifications needed:")
for col in X.columns:
    orig = instance_orig[col].values[0]
    new = instance_cf_increase[col].values[0]
    if orig != new:
        print(f"  • {col}: {orig:.4f} → {new:.4f} (Δ {new-orig:+.4f})")

print(f"\nNew Prediction: ${pred_cf_increase*100:.2f}k (Change: ${(pred_cf_increase-pred_orig)*100:+.2f}k)")

# ============================================================================
# 4b: General Counterfactual - Decrease Price
# ============================================================================
print("\n" + "-"*80)
print("4b: COUNTERFACTUAL TO DECREASE PRICE by $0.3k")
print("-"*80)

instance_cf_decrease = instance_orig.copy()
step = 0.05
target_pred = pred_orig - 0.3
while model.predict(instance_cf_decrease)[0] > target_pred:
    instance_cf_decrease['MedInc'] -= step
    if instance_cf_decrease['MedInc'].values[0] < 0:
        break

pred_cf_decrease = model.predict(instance_cf_decrease)[0]

print(f"\nModifications needed:")
for col in X.columns:
    orig = instance_orig[col].values[0]
    new = instance_cf_decrease[col].values[0]
    if orig != new:
        print(f"  • {col}: {orig:.4f} → {new:.4f} (Δ {new-orig:+.4f})")

print(f"\nNew Prediction: ${pred_cf_decrease*100:.2f}k (Change: ${(pred_cf_decrease-pred_orig)*100:+.2f}k)")

# ============================================================================
# 5a: Actionable Counterfactual (Only MedInc & HouseAge can change)
# ============================================================================
print("\n" + "-"*80)
print("5a: ACTIONABLE COUNTERFACTUAL (Changeable: income, house_age)")
print("-"*80)

instance_actionable = instance_orig.copy()
instance_actionable['MedInc'] = instance_actionable['MedInc'] + 0.5
instance_actionable['HouseAge'] = instance_actionable['HouseAge'] + 10

pred_actionable = model.predict(instance_actionable)[0]

print(f"\nAllowed Changes:")
print(f"  • MedInc: {instance_orig['MedInc'].values[0]:.4f} → {instance_actionable['MedInc'].values[0]:.4f}")
print(f"  • HouseAge: {instance_orig['HouseAge'].values[0]:.4f} → {instance_actionable['HouseAge'].values[0]:.4f}")
print(f"\nNew Prediction: ${pred_actionable*100:.2f}k (Change: ${(pred_actionable-pred_orig)*100:+.2f}k)")

# ============================================================================
# 5b: Realistic Constraint Counterfactual (Latitude & Longitude fixed)
# ============================================================================
print("\n" + "-"*80)
print("5b: REALISTIC CONSTRAINT COUNTERFACTUAL (Fixed: latitude, longitude)")
print("-"*80)

instance_constrained = instance_orig.copy()
# Change only features except Latitude and Longitude
instance_constrained['MedInc'] = instance_constrained['MedInc'] + 0.8
instance_constrained['AveRooms'] = instance_constrained['AveRooms'] + 1
instance_constrained['HouseAge'] = instance_constrained['HouseAge'] + 5

pred_constrained = model.predict(instance_constrained)[0]

print(f"\nFixed Features (Unchanged):")
print(f"  • Latitude: {instance_orig['Latitude'].values[0]:.4f} (FIXED)")
print(f"  • Longitude: {instance_orig['Longitude'].values[0]:.4f} (FIXED)")

print(f"\nVariable Changes:")
print(f"  • MedInc: {instance_orig['MedInc'].values[0]:.4f} → {instance_constrained['MedInc'].values[0]:.4f}")
print(f"  • AveRooms: {instance_orig['AveRooms'].values[0]:.4f} → {instance_constrained['AveRooms'].values[0]:.4f}")
print(f"  • HouseAge: {instance_orig['HouseAge'].values[0]:.4f} → {instance_constrained['HouseAge'].values[0]:.4f}")

print(f"\nNew Prediction: ${pred_constrained*100:.2f}k (Change: ${(pred_constrained-pred_orig)*100:+.2f}k)")

# ============================================================================
# SPECIAL ANALYSIS FOR SUBMISSION
# ============================================================================
print("\n" + "="*80)
print("SPECIAL ANALYSIS FOR SUBMISSION")
print("="*80)

# Get feature importance from SHAP
shap_importance = np.abs(shap_values).mean(axis=0)
feature_importance_df = pd.DataFrame({
    'Feature': X.columns,
    'SHAP_Importance': shap_importance
}).sort_values('SHAP_Importance', ascending=False)

print("\n1️⃣ FEATURE IMPORTANCE (SHAP):")
print(feature_importance_df.to_string(index=False))

# ============================================================================
# Case 1: Where SHAP importance ≠ counterfactual change
# ============================================================================
print("\n" + "-"*80)
print("CASE 1: SHAP Importance ≠ Counterfactual Change")
print("-"*80)

# Check if HouseAge has low SHAP importance but high counterfactual effect
house_age_shap = shap_importance[list(X.columns).index('HouseAge')]

instance_test = instance_orig.copy()
pred_test = model.predict(instance_test)[0]

instance_test['HouseAge'] = instance_test['HouseAge'] + 10
pred_test_modified = model.predict(instance_test)[0]
house_age_effect = pred_test_modified - pred_test

print(f"\nHouseAge Analysis:")
print(f"  • SHAP Importance: {house_age_shap:.4f}")
print(f"  • Direct Effect (when +10 years): {house_age_effect:+.4f}")
print(f"  • Observation: When we add 10 years to house age, price changes by {house_age_effect*100:+.2f}k")
print(f"  • This shows SHAP importance may not reflect direct feature manipulation effects")

# ============================================================================
# Case 2: Surprising feature behavior
# ============================================================================
print("\n" + "-"*80)
print("CASE 2: Surprising Feature Behavior")
print("-"*80)

instance_test2 = instance_orig.copy()
pred_test2 = model.predict(instance_test2)[0]

# Test Population effect
instance_test2['Population'] = instance_test2['Population'] + 500
pred_test2_modified = model.predict(instance_test2)[0]
pop_effect = pred_test2_modified - pred_test2

print(f"\nPopulation Feature Behavior:")
print(f"  • Original Population: {instance_orig['Population'].values[0]:.2f}")
print(f"  • Increased by: 500")
print(f"  • Effect on price: {pop_effect*100:+.2f}k")
print(f"  • Surprising: Population increase has {'NEGATIVE' if pop_effect < 0 else 'POSITIVE'} effect on price!")

# ============================================================================
# Case 3: Model bias observation
# ============================================================================
print("\n" + "-"*80)
print("CASE 3: Model Bias Observation")
print("-"*80)

# Analyze bias across income groups
low_income_mask = X_test['MedInc'] < X_test['MedInc'].quantile(0.25)
high_income_mask = X_test['MedInc'] > X_test['MedInc'].quantile(0.75)

low_income_pred = model.predict(X_test[low_income_mask])
high_income_pred = model.predict(X_test[high_income_mask])

low_income_actual = y_test[low_income_mask]
high_income_actual = y_test[high_income_mask]

low_income_error = np.abs(low_income_pred - low_income_actual).mean()
high_income_error = np.abs(high_income_pred - high_income_actual).mean()

print(f"\nMedian Income-Based Bias Analysis:")
print(f"  • Low Income Group (Bottom 25%):")
print(f"    - Mean Prediction: ${low_income_pred.mean()*100:.2f}k")
print(f"    - Mean Error: ${low_income_error*100:.2f}k")
print(f"  • High Income Group (Top 25%):")
print(f"    - Mean Prediction: ${high_income_pred.mean()*100:.2f}k")
print(f"    - Mean Error: ${high_income_error*100:.2f}k")
print(f"  • Observation: Model has {(high_income_error/low_income_error)*100:.1f}% error ratio")
print(f"    - Indicates potential bias towards {'high' if high_income_error > low_income_error else 'low'} income groups")

# ============================================================================
# Visualizations for Analysis
# ============================================================================
print("\n" + "="*80)
print("Generating Additional Visualizations...")
print("="*80)

# Feature Importance Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# SHAP Importance
axes[0].barh(feature_importance_df['Feature'], feature_importance_df['SHAP_Importance'], color='steelblue')
axes[0].set_xlabel('SHAP Importance (Mean |SHAP value|)')
axes[0].set_title('Feature Contribution (SHAP)')
axes[0].invert_yaxis()

# Feature Importance from model
fi_from_model = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

axes[1].barh(fi_from_model['Feature'], fi_from_model['Importance'], color='coral')
axes[1].set_xlabel('Feature Importance (Model)')
axes[1].set_title('Feature Importance (Random Forest)')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('05_feature_importance_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Feature Importance Comparison saved")

# Prediction vs Actual
fig, ax = plt.subplots(figsize=(10, 6))
indices = np.arange(len(y_test))
ax.scatter(y_test, y_pred_rf, alpha=0.5, s=20)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_xlabel('Actual Price')
ax.set_ylabel('Predicted Price')
ax.set_title('Model Predictions vs Actual Values')
plt.tight_layout()
plt.savefig('06_predictions_vs_actual.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Predictions vs Actual saved")

# Residuals plot
residuals = y_test - y_pred_rf
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y_pred_rf, residuals, alpha=0.5, s=20)
ax.axhline(y=0, color='r', linestyle='--', lw=2)
ax.set_xlabel('Predicted Price')
ax.set_ylabel('Residuals')
ax.set_title('Residuals Plot')
plt.tight_layout()
plt.savefig('07_residuals_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Residuals Plot saved")

# Error by Income Group
fig, ax = plt.subplots(figsize=(10, 6))
income_groups = pd.cut(X_test['MedInc'], bins=5)
errors_by_income = []
income_labels = []

for group in income_groups.cat.categories:
    mask = income_groups == group
    error = np.abs(y_test[mask] - y_pred_rf[mask]).mean()
    errors_by_income.append(error)
    income_labels.append(f"{group.left:.1f}-{group.right:.1f}")

ax.bar(income_labels, errors_by_income, color='seagreen')
ax.set_xlabel('Median Income Range')
ax.set_ylabel('Mean Absolute Error')
ax.set_title('Model Error by Income Group')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('08_error_by_income.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Error by Income Group saved")

# ============================================================================
# Summary Report
# ============================================================================
print("\n" + "="*80)
print("SUMMARY REPORT")
print("="*80)

print(f"""
✓ ANALYSIS COMPLETE!

📊 Model Performance:
   • RMSE: {rmse_rf:.4f}
   • R²: {r2_rf:.4f}
   
📈 Key Findings:
   1. Top 3 Important Features: {', '.join(feature_importance_df['Feature'].head(3).tolist())}
   2. Counterfactual to increase price by $0.5k requires: MedInc increase of ~{instance_cf_increase['MedInc'].values[0] - instance_orig['MedInc'].values[0]:.2f}
   3. Actionable changes (income+, age+10) result in: ${(pred_actionable-pred_orig)*100:+.2f}k price change
   4. Model shows bias in error: {(high_income_error/low_income_error)*100:.1f}% error ratio between income groups

📁 Generated Visualizations:
   • SHAP Bar Plot (Global Importance)
   • SHAP Summary Plot (Feature Distribution)
   • SHAP Waterfall Plot (Local Explanation)
   • SHAP Dependence Plots
   • Feature Importance Comparison
   • Predictions vs Actual
   • Residuals Plot
   • Error by Income Group

✅ All tasks completed successfully!
""")

print("="*80)
