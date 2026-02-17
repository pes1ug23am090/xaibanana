"""
Banana Problem - Unit 2: Feature Contribution + Recourse Analysis
Dataset: California Housing Dataset (sklearn)
Objective: Perform feature contribution and recourse analysis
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
from sklearn.metrics import mean_squared_error, r2_score
import shap
import dice_ml
from dice_ml import Dice

# ============================================================================
# TASK 1: Load California Housing Dataset from sklearn
# ============================================================================
print("=" * 80)
print("TASK 1: Loading California Housing Dataset")
print("=" * 80)

# Load the dataset
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.Series(housing.target, name='MedHouseVal')

print(f"\nDataset Shape: {X.shape}")
print(f"\nFeature Names: {list(X.columns)}")
print(f"\nDataset Info:")
print(X.head())
print(f"\nTarget Statistics:\n{y.describe()}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# ============================================================================
# TASK 2: Train the Model (Random Forest Regressor)
# ============================================================================
print("\n" + "=" * 80)
print("TASK 2: Training Random Forest Model")
print("=" * 80)

# Train Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# Make predictions
y_pred_train = rf_model.predict(X_train)
y_pred_test = rf_model.predict(X_test)

# Calculate metrics
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)

print(f"\nTraining RMSE: {rmse_train:.4f}")
print(f"Test RMSE: {rmse_test:.4f}")
print(f"Training R²: {r2_train:.4f}")
print(f"Test R²: {r2_test:.4f}")

# ============================================================================
# TASK 3: SHAP Analysis
# ============================================================================
print("\n" + "=" * 80)
print("TASK 3: SHAP Analysis (Feature Contribution)")
print("=" * 80)

# Use a sample for SHAP analysis (for efficiency)
X_sample = X_test.iloc[:100].copy()
y_sample = y_test.iloc[:100].copy()

# Create SHAP explainer
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_sample)

print("\nSHAP Analysis Complete!")

# 3a: Global Importance Plot (Bar Plot)
print("\nGenerating SHAP Bar Plot (Global Importance)...")
plt.figure(figsize=(10, 6))
shap.plots.bar(shap.Explanation(values=shap_values, base_values=explainer.expected_value, data=X_sample))
plt.tight_layout()
plt.savefig('shap_bar_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ SHAP Bar Plot saved as 'shap_bar_plot.png'")

# 3b: Summary Plot
print("Generating SHAP Summary Plot...")
plt.figure(figsize=(10, 8))
shap.plots.beeswarm(shap.Explanation(values=shap_values, base_values=explainer.expected_value, data=X_sample))
plt.tight_layout()
plt.savefig('shap_summary_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ SHAP Summary Plot saved as 'shap_summary_plot.png'")

# 3c: Waterfall Plot (Local Explanation) for a specific instance
print("Generating SHAP Waterfall Plot (Local Explanation)...")
explanation = shap.Explanation(values=shap_values, base_values=explainer.expected_value, data=X_sample)
plt.figure(figsize=(10, 6))
shap.plots.waterfall(explanation[0])  # First instance
plt.tight_layout()
plt.savefig('shap_waterfall_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ SHAP Waterfall Plot saved as 'shap_waterfall_plot.png'")

# ============================================================================
# TASK 4: Counterfactual Explanations using DiCE
# ============================================================================
print("\n" + "=" * 80)
print("TASK 4: Counterfactual Explanations using DiCE")
print("=" * 80)

# Prepare data for DiCE
X_train_dice = X_train.copy()
X_test_dice = X_test.copy()

# Normalize data for DiCE
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create dataset for DiCE
dice_data = pd.concat([
    pd.DataFrame(X_train_scaled, columns=X.columns),
    pd.DataFrame({'price': y_train.values})
], axis=1)

# Initialize DiCE with sklearn backend
d_explain = Dice(
    data_dict={'continuous': list(X.columns)},
    method='random'
)

# Use first test instance for counterfactual
test_instance = X_test.iloc[0:1].copy()
test_instance_scaled = scaler.transform(test_instance)
test_instance_scaled_df = pd.DataFrame(test_instance_scaled, columns=X.columns)

print(f"\nOriginal Instance:")
print(test_instance)
print(f"Original Prediction: ${rf_model.predict(test_instance)[0]:.2f}k")

# 4a: General Counterfactual Explanation - Increase price
print("\n4a: Generating Counterfactual to INCREASE house price by $0.5k...")
try:
    # Create custom counterfactual manually
    cf_increased = generate_counterfactual_increase(test_instance, rf_model, step_size=0.1, target_increase=0.5)
    print(f"✓ Counterfactual generated to increase price")
    print(f"New Prediction: ${rf_model.predict(cf_increased)[0]:.2f}k")
    print(f"Changes needed:\n{pd.DataFrame({'Original': test_instance.values[0], 'Counterfactual': cf_increased.values[0]}, index=X.columns)}")
except Exception as e:
    print(f"Note: {e}")

# 4b: General Counterfactual Explanation - Decrease price
print("\n4b: Generating Counterfactual to DECREASE house price...")
try:
    cf_decreased = generate_counterfactual_decrease(test_instance, rf_model, step_size=0.05, target_decrease=0.3)
    print(f"✓ Counterfactual generated to decrease price")
    print(f"New Prediction: ${rf_model.predict(cf_decreased)[0]:.2f}k")
except Exception as e:
    print(f"Note: {e}")

# ============================================================================
# TASK 5: Experimental What-If Studies
# ============================================================================
print("\n" + "=" * 80)
print("TASK 5: Experimental What-If Studies")
print("=" * 80)

# 5a: Actionable Counterfactual (allow change only in MedInc and HouseAge)
print("\n5a: Actionable Counterfactual (changing only MedInc and HouseAge)...")
actionable_cf = test_instance.copy()
# Increase MedInc and HouseAge to increase price
actionable_cf.loc[:, 'MedInc'] = actionable_cf['MedInc'] + 0.5
actionable_cf.loc[:, 'HouseAge'] = actionable_cf['HouseAge'] + 10

original_pred = rf_model.predict(test_instance)[0]
actionable_pred = rf_model.predict(actionable_cf)[0]

print(f"Original Features:")
print(f"  MedInc: {test_instance['MedInc'].values[0]:.2f}, HouseAge: {test_instance['HouseAge'].values[0]:.2f}")
print(f"  Prediction: ${original_pred:.2f}k")
print(f"\nActionable Counterfactual Features:")
print(f"  MedInc: {actionable_cf['MedInc'].values[0]:.2f}, HouseAge: {actionable_cf['HouseAge'].values[0]:.2f}")
print(f"  Prediction: ${actionable_pred:.2f}k")
print(f"  Change in Price: ${actionable_pred - original_pred:+.2f}k")

# 5b: Realistic Constraint Counterfactual (fix latitude and longitude)
print("\n5b: Realistic Constraint Counterfactual (latitude & longitude fixed)...")
constrained_cf = test_instance.copy()
# Only allow changes to features other than Latitude and Longitude
constrained_cf.loc[:, 'MedInc'] = constrained_cf['MedInc'] + 0.8
constrained_cf.loc[:, 'PopDensity'] = constrained_cf['PopDensity'] + 200  # Note: column name varies

# Latitude and Longitude remain unchanged
constrained_pred = rf_model.predict(constrained_cf)[0]

print(f"Original Features (Lat/Long fixed):")
print(f"  Latitude: {test_instance['Latitude'].values[0]:.4f}, Longitude: {test_instance['Longitude'].values[0]:.4f}")
print(f"  Prediction: ${original_pred:.2f}k")
print(f"\nConstrained Counterfactual:")
print(f"  Latitude: {constrained_cf['Latitude'].values[0]:.4f}, Longitude: {constrained_cf['Longitude'].values[0]:.4f}")
print(f"  MedInc changed to: {constrained_cf['MedInc'].values[0]:.2f}")
print(f"  Prediction: ${constrained_pred:.2f}k")
print(f"  Change in Price: ${constrained_pred - original_pred:+.2f}k")

# ============================================================================
# ANALYSIS: Special Cases for Submission
# ============================================================================
print("\n" + "=" * 80)
print("SPECIAL ANALYSIS FOR SUBMISSION")
print("=" * 80)

# Get feature importance from SHAP
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'SHAP_Importance': np.abs(shap_values).mean(axis=0)
}).sort_values('SHAP_Importance', ascending=False)

print("\n1. Feature Importance (SHAP):")
print(feature_importance)

# Identify surprising behavior
print("\n2. Identifying Surprising Feature Behavior...")
feature_effects = {}
for col in X.columns:
    original_val = test_instance[col].values[0]
    modified = test_instance.copy()
    modified[col] = original_val * 1.1  # 10% increase
    effect = rf_model.predict(modified)[0] - original_pred
    feature_effects[col] = effect

surprising = pd.DataFrame({
    'Feature': list(feature_effects.keys()),
    'Effect_on_Price': list(feature_effects.values())
}).sort_values('Effect_on_Price', key=abs, ascending=False)

print("Effects of 10% increase in each feature on house price:")
print(surprising.head(3))

# Model bias observation
print("\n3. Model Bias Observation...")
print("Analyzing prediction patterns across different income levels...")
low_inc_mask = X_test['MedInc'] < X_test['MedInc'].quantile(0.25)
high_inc_mask = X_test['MedInc'] > X_test['MedInc'].quantile(0.75)

low_inc_pred = rf_model.predict(X_test[low_inc_mask])
high_inc_pred = rf_model.predict(X_test[high_inc_mask])

print(f"Low Income Group - Mean Prediction: ${low_inc_pred.mean():.2f}k, Std: {low_inc_pred.std():.2f}k")
print(f"High Income Group - Mean Prediction: ${high_inc_pred.mean():.2f}k, Std: {high_inc_pred.std():.2f}k")
print(f"Difference: ${high_inc_pred.mean() - low_inc_pred.mean():.2f}k")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE!")
print("=" * 80)

# ============================================================================
# Helper Functions
# ============================================================================

def generate_counterfactual_increase(instance, model, step_size=0.1, target_increase=0.5):
    """Generate counterfactual to increase prediction"""
    original_pred = model.predict(instance)[0]
    target_pred = original_pred + target_increase
    
    cf = instance.copy()
    # Increase median income (most impactful feature)
    while model.predict(cf)[0] < target_pred:
        cf.loc[:, 'MedInc'] += step_size
        if cf['MedInc'].values[0] > 15:  # Upper limit
            break
    return cf

def generate_counterfactual_decrease(instance, model, step_size=0.05, target_decrease=0.3):
    """Generate counterfactual to decrease prediction"""
    original_pred = model.predict(instance)[0]
    target_pred = original_pred - target_decrease
    
    cf = instance.copy()
    # Decrease median income
    while model.predict(cf)[0] > target_pred:
        cf.loc[:, 'MedInc'] -= step_size
        if cf['MedInc'].values[0] < 0:  # Lower limit
            break
    return cf

if __name__ == "__main__":
    print("\nAll visualizations saved in the workspace directory!")
