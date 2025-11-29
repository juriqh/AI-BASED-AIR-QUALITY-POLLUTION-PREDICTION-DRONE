import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("⚠️  statsmodels not available - VIF calculation will be skipped")
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except (ImportError, Exception) as e:
    HAS_XGBOOST = False
    print("⚠️  xgboost not available - will use sklearn models only")
    if "libomp" in str(e) or "OpenMP" in str(e):
        print("   (Note: Install libomp with 'brew install libomp' to enable XGBoost)")
import joblib
import numpy as np
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("all_locations_synthetic.csv")

features = [
    "temperature",
    "humidity",
    "hour",
    "distance_to_station",
    "wind_speed",
    "wind_dir",  # added - wind direction could be important
    "traffic_level",
    "source_strength",
    "location_id",  # Add location as feature
]

# ============================================================================
# BINARY CLASSIFICATION TARGET: Polluted (1) vs Not Polluted (0)
# ============================================================================
# PM2.5 threshold for "polluted" classification
# Common thresholds:
#   - WHO guideline: 15 μg/m³ (24-hour average)
#   - US EPA: 35 μg/m³ (24-hour average)
#   - EU limit: 25 μg/m³ (24-hour average)
PM25_THRESHOLD = 15.0  # μg/m³ - WHO guideline (can be adjusted)

print(f"\n🎯 Binary Classification Target: Air is Polluted (PM2.5 > {PM25_THRESHOLD} μg/m³)")
print("=" * 80)

# Create binary target from PM2.5
if "pm2.5" not in df.columns:
    raise ValueError("PM2.5 column not found in dataset")

# Convert PM2.5 to binary: 1 = polluted, 0 = not polluted
y_binary = (df["pm2.5"] > PM25_THRESHOLD).astype(int)
polluted_count = y_binary.sum()
not_polluted_count = len(y_binary) - polluted_count
polluted_pct = (polluted_count / len(y_binary)) * 100

print(f"📊 Class Distribution:")
print(f"   Polluted (1):   {polluted_count:,} samples ({polluted_pct:.1f}%)")
print(f"   Not Polluted (0): {not_polluted_count:,} samples ({100-polluted_pct:.1f}%)")

if polluted_pct < 5 or polluted_pct > 95:
    print(f"\n⚠️  Warning: Severe class imbalance detected!")
    print(f"   Consider adjusting threshold or using class_weight='balanced'")

target = "is_polluted"  # Binary classification target

# Validate features exist
missing_features = [f for f in features if f not in df.columns]
if missing_features:
    raise ValueError(f"Missing features: {missing_features}")

# Check for missing values
missing_in_features = df[features].isnull().sum().sum()

if missing_in_features > 0:
    print(f"⚠️ Warning: {missing_in_features} missing values in features")
    print(df[features].isnull().sum())

# Prepare features with proper encoding
X = df[features].copy()
y = y_binary.copy()  # Use binary target

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================
print("\n🔧 Feature Engineering:")

# 1. Encode wind direction as sin/cos (circular feature: 0° = 360°)
if "wind_dir" in X.columns:
    X["wind_dir_sin"] = np.sin(np.radians(X["wind_dir"]))
    X["wind_dir_cos"] = np.cos(np.radians(X["wind_dir"]))
    X = X.drop("wind_dir", axis=1)
    print("  ✓ Encoded wind_dir as sin/cos (circular feature)")

# 2. Encode hour as sin/cos (circular: 23:59 is close to 00:00)
# Keep original hour for interactions, then we'll drop it later if needed
if "hour" in X.columns:
    X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
    X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)
    print("  ✓ Encoded hour as sin/cos (cyclic feature)")

# 2b. Encode location_id as one-hot (categorical feature)
if "location_id" in X.columns:
    # Keep location_id as numeric for tree-based models (they handle it well)
    # But create location-specific features
    X["location_id"] = X["location_id"].astype(int)
    print("  ✓ Encoded location_id as integer (tree models handle it well)")

# 3. Create interaction features (multiplicative relationships)
print("  ✓ Creating interaction features...")
if "distance_to_station" in X.columns and "wind_speed" in X.columns:
    # Distance × Wind: how wind affects pollution at different distances
    X["distance_wind_interaction"] = X["distance_to_station"] * X["wind_speed"]
    
if "traffic_level" in X.columns and "source_strength" in X.columns:
    # Traffic × Source: combined emission effect
    X["traffic_source_interaction"] = X["traffic_level"] * X["source_strength"]
    
if "temperature" in X.columns and "humidity" in X.columns:
    # Temp × Humidity: weather conditions affect dispersion
    X["temp_humidity_interaction"] = X["temperature"] * X["humidity"]
    
if "distance_to_station" in X.columns and "source_strength" in X.columns:
    # Distance × Source: inverse distance law for pollution
    X["distance_source_interaction"] = X["source_strength"] / (X["distance_to_station"] + 1)

# 4. Create polynomial features for key relationships
print("  ✓ Creating polynomial features...")
if "distance_to_station" in X.columns:
    # Inverse distance squared (pollution follows inverse square law)
    X["distance_inverse"] = 1 / (X["distance_to_station"] + 1)
    X["distance_squared"] = X["distance_to_station"] ** 2
    
if "wind_speed" in X.columns:
    # Wind speed squared (non-linear dispersion effect)
    X["wind_speed_squared"] = X["wind_speed"] ** 2
    X["wind_speed_inverse"] = 1 / (X["wind_speed"] + 0.1)  # Avoid division by zero

# 5. Create ratio features
if "temperature" in X.columns and "humidity" in X.columns:
    # Temperature/Humidity ratio (comfort index affects dispersion)
    X["temp_humidity_ratio"] = X["temperature"] / (X["humidity"] + 1)
    
if "wind_speed" in X.columns and "distance_to_station" in X.columns:
    # Wind/Distance ratio (dispersion efficiency)
    X["wind_distance_ratio"] = X["wind_speed"] / (X["distance_to_station"] + 1)

print(f"  ✓ Total features after engineering: {X.shape[1]}")

# Remove rows with ANY missing values (in features or target)
mask = ~(X.isnull().any(axis=1) | y.isnull())
X = X[mask]
y = y[mask]

# Check for infinite values
has_inf_X = np.isinf(X.values).any(axis=1)
has_inf_y = np.isinf(y.values)
if has_inf_X.any() or has_inf_y.any():
    print("⚠️ Warning: Infinite values detected, removing them")
    mask = ~(has_inf_X | has_inf_y)
    X = X[mask]
    y = y[mask]

print(f"Using {len(X)} samples for training (removed {len(df) - len(X)} rows with missing/infinite values)")

# ============================================================================
# MULTICOLLINEARITY DETECTION & HANDLING
# ============================================================================
print("\n🔍 Multicollinearity Analysis:")

# Calculate VIF (Variance Inflation Factor) for numeric features
def calculate_vif(X_data):
    """Calculate VIF for each feature"""
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X_data.columns
    vif_data["VIF"] = [variance_inflation_factor(X_data.values, i) 
                      for i in range(X_data.shape[1])]
    return vif_data.sort_values("VIF", ascending=False)

# Check VIF (only on numeric features, no missing values)
if HAS_STATSMODELS:
    X_for_vif = X.select_dtypes(include=[np.number])
    if len(X_for_vif.columns) > 1 and len(X_for_vif) > len(X_for_vif.columns):
        try:
            # Sample for VIF calculation if dataset is too large (VIF is computationally expensive)
            if len(X_for_vif) > 10000:
                X_vif_sample = X_for_vif.sample(10000, random_state=42)
            else:
                X_vif_sample = X_for_vif
                
            vif_scores = calculate_vif(X_vif_sample)
            high_vif = vif_scores[vif_scores["VIF"] > 10]
            
            if len(high_vif) > 0:
                print(f"  ⚠️  {len(high_vif)} features with VIF > 10 (multicollinearity detected):")
                print(high_vif.head(10).to_string(index=False))
            else:
                print("  ✓ No severe multicollinearity detected (all VIF < 10)")
        except Exception as e:
            print(f"  ⚠️  Could not calculate VIF: {e}")

# Handle temperature-humidity multicollinearity (check correlation directly)
if "temperature" in X.columns and "humidity" in X.columns:
    temp_hum_corr = X["temperature"].corr(X["humidity"])
    if abs(temp_hum_corr) > 0.8:
        print(f"\n  ⚠️  High correlation between temperature and humidity: {temp_hum_corr:.3f}")
        print("  💡 Dropping 'humidity' to reduce multicollinearity (keeping temperature)")
        X = X.drop("humidity", axis=1, errors='ignore')
        # Also drop humidity-related engineered features
        X = X.drop([col for col in X.columns if 'humidity' in col.lower()], axis=1, errors='ignore')
        print(f"  ✓ Removed humidity. Remaining features: {X.shape[1]}")

# ============================================================================
# FEATURE SELECTION (Remove low-importance features)
# ============================================================================
print("\n🔍 Feature Selection:")

# Quick feature importance check with a simple model
temp_model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1, max_depth=10, class_weight='balanced')
temp_model.fit(X, y)
feature_importance_temp = pd.Series(temp_model.feature_importances_, index=X.columns).sort_values(ascending=False)

# Remove features with very low importance (< 0.001)
low_importance_threshold = 0.001
low_importance_features = feature_importance_temp[feature_importance_temp < low_importance_threshold].index.tolist()
if low_importance_features:
    print(f"  Removing {len(low_importance_features)} low-importance features (< {low_importance_threshold}):")
    print(f"    {', '.join(low_importance_features[:10])}")
    X = X.drop(low_importance_features, axis=1)
    print(f"  ✓ Remaining features: {X.shape[1]}")

# Split data (with stratification to maintain class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n📊 Train set: {len(X_train):,} samples | Test set: {len(X_test):,} samples")
print(f"   Train - Polluted: {y_train.sum():,} ({y_train.mean()*100:.1f}%) | Not Polluted: {(1-y_train).sum():,} ({(1-y_train.mean())*100:.1f}%)")
print(f"   Test  - Polluted: {y_test.sum():,} ({y_test.mean()*100:.1f}%) | Not Polluted: {(1-y_test).sum():,} ({(1-y_test.mean())*100:.1f}%)")

# ============================================================================
# MODEL TRAINING - MULTIPLE MODELS WITH HYPERPARAMETER TUNING
# ============================================================================
print("\n🤖 Training Multiple Models...")
print("=" * 80)

models = {}
results = {}

# 1. Random Forest with hyperparameter tuning
print("\n1️⃣  Random Forest (with hyperparameter tuning)...")
rf_param_grid = {
    'n_estimators': [200, 300, 400],
    'max_depth': [15, 20, 25, None],
    'min_samples_split': [5, 10, 15],
    'min_samples_leaf': [2, 4, 6],
    'max_features': ['sqrt', 'log2', None],
    'class_weight': ['balanced', None]
}

rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
rf_search = RandomizedSearchCV(
    rf_base, rf_param_grid, n_iter=20, cv=3, 
    scoring='f1', n_jobs=-1, random_state=42, verbose=0
)
rf_search.fit(X_train, y_train)
models['RandomForest'] = rf_search.best_estimator_

rf_pred = models['RandomForest'].predict(X_test)
results['RandomForest'] = {
    'Accuracy': accuracy_score(y_test, rf_pred),
    'Precision': precision_score(y_test, rf_pred),
    'Recall': recall_score(y_test, rf_pred),
    'F1': f1_score(y_test, rf_pred),
    'params': rf_search.best_params_
}
print(f"  ✓ Best params: {rf_search.best_params_}")
print(f"  ✓ Accuracy: {results['RandomForest']['Accuracy']:.4f}, F1: {results['RandomForest']['F1']:.4f}, Precision: {results['RandomForest']['Precision']:.4f}, Recall: {results['RandomForest']['Recall']:.4f}")

# 2. Gradient Boosting
print("\n2️⃣  Gradient Boosting...")
gb_param_grid = {
    'n_estimators': [200, 300],
    'max_depth': [5, 7, 9],
    'learning_rate': [0.05, 0.1, 0.15],
    'min_samples_split': [5, 10],
    'min_samples_leaf': [2, 4]
}

gb_base = GradientBoostingClassifier(random_state=42)
gb_search = RandomizedSearchCV(
    gb_base, gb_param_grid, n_iter=15, cv=3,
    scoring='f1', n_jobs=-1, random_state=42, verbose=0
)
gb_search.fit(X_train, y_train)
models['GradientBoosting'] = gb_search.best_estimator_

gb_pred = models['GradientBoosting'].predict(X_test)
results['GradientBoosting'] = {
    'Accuracy': accuracy_score(y_test, gb_pred),
    'Precision': precision_score(y_test, gb_pred),
    'Recall': recall_score(y_test, gb_pred),
    'F1': f1_score(y_test, gb_pred),
    'params': gb_search.best_params_
}
print(f"  ✓ Best params: {gb_search.best_params_}")
print(f"  ✓ Accuracy: {results['GradientBoosting']['Accuracy']:.4f}, F1: {results['GradientBoosting']['F1']:.4f}, Precision: {results['GradientBoosting']['Precision']:.4f}, Recall: {results['GradientBoosting']['Recall']:.4f}")

# 3. XGBoost (if available)
if HAS_XGBOOST:
    print("\n3️⃣  XGBoost...")
    xgb_param_grid = {
        'n_estimators': [200, 300],
        'max_depth': [5, 7, 9],
        'learning_rate': [0.05, 0.1, 0.15],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
        'scale_pos_weight': [1, 2, 3]  # For handling class imbalance
    }
    
    xgb_base = xgb.XGBClassifier(random_state=42, n_jobs=-1, tree_method='hist', eval_metric='logloss')
    xgb_search = RandomizedSearchCV(
        xgb_base, xgb_param_grid, n_iter=15, cv=3,
        scoring='f1', n_jobs=-1, random_state=42, verbose=0
    )
    xgb_search.fit(X_train, y_train)
    models['XGBoost'] = xgb_search.best_estimator_
    
    xgb_pred = models['XGBoost'].predict(X_test)
    results['XGBoost'] = {
        'Accuracy': accuracy_score(y_test, xgb_pred),
        'Precision': precision_score(y_test, xgb_pred),
        'Recall': recall_score(y_test, xgb_pred),
        'F1': f1_score(y_test, xgb_pred),
        'params': xgb_search.best_params_
    }
    print(f"  ✓ Best params: {xgb_search.best_params_}")
    print(f"  ✓ Accuracy: {results['XGBoost']['Accuracy']:.4f}, F1: {results['XGBoost']['F1']:.4f}, Precision: {results['XGBoost']['Precision']:.4f}, Recall: {results['XGBoost']['Recall']:.4f}")

# ============================================================================
# ENSEMBLE MODEL (Voting Classifier)
# ============================================================================
print("\n4️⃣  Creating Ensemble Model (Voting Classifier)...")

# Select top 2-3 models for ensemble
sorted_models = sorted(results.items(), key=lambda x: x[1]['F1'], reverse=True)
top_models = sorted_models[:min(3, len(sorted_models))]

ensemble_models = [(name, models[name]) for name, _ in top_models]
ensemble = VotingClassifier(estimators=ensemble_models, voting='soft', weights=[r['F1'] for _, r in top_models])
ensemble.fit(X_train, y_train)

ensemble_pred = ensemble.predict(X_test)
results['Ensemble'] = {
    'Accuracy': accuracy_score(y_test, ensemble_pred),
    'Precision': precision_score(y_test, ensemble_pred),
    'Recall': recall_score(y_test, ensemble_pred),
    'F1': f1_score(y_test, ensemble_pred),
    'params': f"Combined: {', '.join([name for name, _ in top_models])}"
}
models['Ensemble'] = ensemble
print(f"  ✓ Accuracy: {results['Ensemble']['Accuracy']:.4f}, F1: {results['Ensemble']['F1']:.4f}, Precision: {results['Ensemble']['Precision']:.4f}, Recall: {results['Ensemble']['Recall']:.4f}")

# ============================================================================
# RESULTS SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("📊 FINAL MODEL COMPARISON")
print("=" * 80)

results_df = pd.DataFrame(results).T
results_df = results_df.sort_values('F1', ascending=False)
print("\n" + results_df[['Accuracy', 'Precision', 'Recall', 'F1']].to_string())

# Select best model (by F1 score)
best_model_name = results_df.index[0]
best_model = models[best_model_name]
print(f"\n🏆 Best Model: {best_model_name}")
print(f"   Accuracy:  {results_df.loc[best_model_name, 'Accuracy']:.4f}")
print(f"   Precision: {results_df.loc[best_model_name, 'Precision']:.4f}")
print(f"   Recall:   {results_df.loc[best_model_name, 'Recall']:.4f}")
print(f"   F1 Score:  {results_df.loc[best_model_name, 'F1']:.4f}")

# Confusion Matrix
best_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, best_pred)
print(f"\n📊 Confusion Matrix:")
print(f"                  Predicted")
print(f"                Not Poll  Polluted")
print(f"Actual Not Poll    {cm[0,0]:6d}    {cm[0,1]:6d}")
print(f"       Polluted    {cm[1,0]:6d}    {cm[1,1]:6d}")

# Classification Report
print(f"\n📋 Classification Report:")
print(classification_report(y_test, best_pred, target_names=['Not Polluted', 'Polluted']))

# Feature importance from best model
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n🔍 Feature Importance (Top 15):")
    print(feature_importance.head(15).to_string(index=False))

# Save best model
joblib.dump(best_model, "gasstation_pollution_classifier.pkl")
print(f"\n✅ Best model ({best_model_name}) saved to gasstation_pollution_classifier.pkl")
print(f"   Threshold used: PM2.5 > {PM25_THRESHOLD} μg/m³ = Polluted")

# Save all models
joblib.dump(models, "all_models.pkl")
print("✅ All models saved to all_models.pkl")
