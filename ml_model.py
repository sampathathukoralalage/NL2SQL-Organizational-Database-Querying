"""
ml_model.py
===========
ML Risk Prediction Model for Fixed Asset Management
Uses Random Forest Classifier + manual SHAP-style feature importance

What this file does (plain English):
--------------------------------------
1. Loads your 100 assets from assets.db
2. Converts text columns (condition, status, category) into numbers
   because ML models only understand numbers
3. Trains a Random Forest — think of it as 100 decision trees
   all voting together on whether an asset is High or Medium risk
4. Saves the trained model to a file (random_forest_model.pkl)
   so the app can load it instantly without retraining every time
5. Provides a predict() function: given one asset, returns its
   predicted risk level + a plain-English explanation of why
6. Provides a get_feature_importance() function: returns a ranked
   list of which factors matter most across ALL assets
"""

import os
import sqlite3
import pickle
import pandas as pd
import numpy as np
from datetime import datetime

# ── WHERE IS THE DATABASE AND MODEL FILE ─────────────────────────────────────
DB_FILE    = "assets.db"
MODEL_FILE = "random_forest_model.pkl"


# ════════════════════════════════════════════════════════════════════════════
# STEP 1: LOAD AND PREPARE DATA
# ════════════════════════════════════════════════════════════════════════════

def load_and_prepare_data():
    """
    Loads assets from the database and converts everything into numbers.

    Plain English explanation:
    - ML models cannot understand words like 'Good' or 'Poor'
    - We convert them: Good=2, Fair=1, Poor=0
    - We calculate how old each asset is in years
    - We calculate how many days since last maintenance
    - We note whether the warranty has expired (1=yes, 0=no)

    Returns:
        X : the feature matrix (input data — what the model learns FROM)
        y : the labels (what the model is trying to predict — risk level)
        feature_names : list of column names in X
    """
    conn = sqlite3.connect(DB_FILE)
    df   = pd.read_sql_query("SELECT * FROM assets", conn)
    conn.close()

    today = datetime.now()

    # ── Feature 1: Asset age in years ─────────────────────────────────────
    # Older assets are more likely to be high risk
    df['age_years'] = df['purchase_date'].apply(
        lambda d: (today - datetime.strptime(d, "%Y-%m-%d")).days / 365.25
    )

    # ── Feature 2: Days since last maintenance ────────────────────────────
    # Assets with no recent maintenance are higher risk
    # If last_maintenance is NULL (never maintained), we use 999 days
    def days_since_maint(d):
        if pd.isna(d) or d is None:
            return 999
        return (today - datetime.strptime(d, "%Y-%m-%d")).days

    df['days_since_maintenance'] = df['last_maintenance'].apply(days_since_maint)

    # ── Feature 3: Warranty expired (1 = expired, 0 = still valid) ───────
    df['warranty_expired'] = df['warranty_expiry'].apply(
        lambda d: 1 if datetime.strptime(d, "%Y-%m-%d") < today else 0
    )

    # ── Feature 4: Condition encoded as a number ──────────────────────────
    # Poor=0 (most risk), Fair=1 (medium risk), Good=2 (least risk)
    condition_map = {'Poor': 0, 'Fair': 1, 'Good': 2}
    df['condition_encoded'] = df['condition'].map(condition_map)

    # ── Feature 5: Depreciation rate ─────────────────────────────────────
    # Assets that depreciate faster (e.g. laptops at 25%/yr) reach
    # end-of-life sooner, contributing to higher risk
    # Already a number in the database — use as-is

    # ── Feature 6: Purchase cost ──────────────────────────────────────────
    # Expensive assets may receive more attention but also have more
    # complex maintenance requirements
    # Already a number — use as-is

    # ── Feature 7: Current value as % of original cost ───────────────────
    # A very low current value relative to purchase cost signals
    # an asset nearing end of useful life
    df['value_ratio'] = df['current_value'] / df['purchase_cost']

    # ── Feature 8: Status encoded ─────────────────────────────────────────
    # Needs Repair = 2 (high risk signal)
    # Under Maintenance = 1
    # Active = 0
    # Decommissioned = 3 (already failed)
    status_map = {'Active': 0, 'Under Maintenance': 1, 'Needs Repair': 2, 'Decommissioned': 3}
    df['status_encoded'] = df['status'].map(status_map).fillna(0)

    # ── Target variable: risk level ───────────────────────────────────────
    # High=1, Medium=0  (binary classification — two classes)
    # Note: our DB only has High and Medium (no Low in this dataset)
    risk_map = {'High': 1, 'Medium': 0, 'Low': 0}
    df['risk_binary'] = df['risk_level'].map(risk_map)

    # ── Select which columns to use as features ───────────────────────────
    feature_names = [
        'age_years',
        'days_since_maintenance',
        'warranty_expired',
        'condition_encoded',
        'depreciation_rate',
        'purchase_cost',
        'value_ratio',
        'status_encoded'
    ]

    X = df[feature_names].values   # input matrix  (100 rows × 8 columns)
    y = df['risk_binary'].values   # labels        (100 values: 0 or 1)

    return X, y, feature_names, df


# ════════════════════════════════════════════════════════════════════════════
# STEP 2: TRAIN THE RANDOM FOREST
# ════════════════════════════════════════════════════════════════════════════

def train_model():
    """
    Trains a Random Forest classifier and saves it to disk.

    Plain English: A Random Forest builds 200 decision trees.
    Each tree is trained on a slightly different random sample of your data.
    When predicting, all 200 trees vote — the majority wins.
    This makes it much more reliable than a single decision tree.

    We use cross-validation to get an honest accuracy estimate:
    - Split data into 5 equal groups
    - Train on 4 groups, test on the 5th
    - Repeat 5 times so every group is tested once
    - Average the 5 accuracy scores
    This avoids overfitting (where model memorises training data).
    """
    # Import here so the file works even before install
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import classification_report

    print("Loading and preparing data...")
    X, y, feature_names, df = load_and_prepare_data()
    print(f"  Dataset: {X.shape[0]} assets, {X.shape[1]} features")
    print(f"  Class distribution: High={y.sum()}, Medium/Low={len(y)-y.sum()}")

    # Build the model pipeline:
    # StandardScaler: rescales all features to same range (0-1)
    #   so age_years and purchase_cost don't dominate just because
    #   one has bigger numbers
    # RandomForestClassifier: the actual ML model
    #   n_estimators=200 → use 200 trees
    #   random_state=42  → same result every time you run it
    #   class_weight='balanced' → handles the imbalance between
    #   71 High risk and 29 Medium risk assets fairly
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=3,
            random_state=42,
            class_weight='balanced'
        ))
    ])

    # Cross-validation — honest accuracy measurement
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')

    print(f"\n  Cross-validation accuracy scores: {[f'{s:.3f}' for s in cv_scores]}")
    print(f"  Mean accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Train on ALL data now (after honest evaluation above)
    pipeline.fit(X, y)

    # Get feature importances from the Random Forest
    # These tell us which features the model relies on most
    importances = pipeline.named_steps['model'].feature_importances_
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)

    print("\n  Feature importances (which factors matter most):")
    for _, row in importance_df.iterrows():
        bar = '█' * int(row['importance'] * 40)
        print(f"    {row['feature']:30s} {bar} {row['importance']:.3f}")

    # Save the trained model + feature names to a file
    model_data = {
        'pipeline':      pipeline,
        'feature_names': feature_names,
        'cv_mean':       cv_scores.mean(),
        'cv_std':        cv_scores.std(),
        'importances':   importance_df,
    }
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model_data, f)

    print(f"\n  Model saved to {MODEL_FILE}")
    return model_data


# ════════════════════════════════════════════════════════════════════════════
# STEP 3: LOAD THE SAVED MODEL
# ════════════════════════════════════════════════════════════════════════════

def load_model():
    """
    Loads the pre-trained model from disk.
    If no model file exists yet, trains one first.
    """
    if not os.path.exists(MODEL_FILE):
        print("No saved model found — training now...")
        return train_model()

    with open(MODEL_FILE, 'rb') as f:
        model_data = pickle.load(f)
    return model_data


# ════════════════════════════════════════════════════════════════════════════
# STEP 4: PREDICT RISK FOR A SINGLE ASSET
# ════════════════════════════════════════════════════════════════════════════

def predict_asset_risk(asset_row, model_data):
    """
    Given one asset (a dictionary of its attributes), predicts its risk level
    and returns a plain-English explanation of WHY.

    Parameters:
        asset_row  : dict — one row from the assets table
        model_data : the loaded model dictionary

    Returns:
        prediction   : 'High' or 'Medium'
        probability  : confidence (0.0 to 1.0)
        explanation  : list of plain-English reason strings
        contributions: dict of {feature: contribution_score}
    """
    today    = datetime.now()
    pipeline = model_data['pipeline']
    feature_names = model_data['feature_names']

    # ── Build feature vector for this asset ───────────────────────────────
    purchase_date = asset_row.get('purchase_date', '')
    last_maint    = asset_row.get('last_maintenance')
    warranty_exp  = asset_row.get('warranty_expiry', '')

    age_years = (today - datetime.strptime(purchase_date, "%Y-%m-%d")).days / 365.25 \
                if purchase_date else 5.0

    days_since = 999
    if last_maint and not pd.isna(last_maint):
        try:
            days_since = (today - datetime.strptime(str(last_maint), "%Y-%m-%d")).days
        except:
            days_since = 999

    warranty_expired = 0
    if warranty_exp:
        try:
            warranty_expired = 1 if datetime.strptime(warranty_exp, "%Y-%m-%d") < today else 0
        except:
            warranty_expired = 0

    condition_map = {'Poor': 0, 'Fair': 1, 'Good': 2}
    condition_enc = condition_map.get(asset_row.get('condition', 'Good'), 2)

    status_map = {'Active': 0, 'Under Maintenance': 1, 'Needs Repair': 2, 'Decommissioned': 3}
    status_enc = status_map.get(asset_row.get('status', 'Active'), 0)

    purchase_cost = float(asset_row.get('purchase_cost', 1000))
    current_value = float(asset_row.get('current_value', purchase_cost * 0.5))
    dep_rate      = float(asset_row.get('depreciation_rate', 0.2))
    value_ratio   = current_value / purchase_cost if purchase_cost > 0 else 0.5

    feature_vector = np.array([[
        age_years,
        days_since,
        warranty_expired,
        condition_enc,
        dep_rate,
        purchase_cost,
        value_ratio,
        status_enc
    ]])

    # ── Get prediction and probability ────────────────────────────────────
    pred_label  = pipeline.predict(feature_vector)[0]
    pred_proba  = pipeline.predict_proba(feature_vector)[0]

    # pred_label: 1 = High risk, 0 = Medium/Low risk
    risk_level  = 'High' if pred_label == 1 else 'Medium'
    # Probability of the predicted class (confidence)
    confidence  = max(pred_proba)

    # ── Calculate per-feature contributions (manual SHAP-style) ──────────
    # We use the feature importances from the Random Forest combined
    # with how extreme each feature value is for this specific asset.
    # This gives an approximation of "how much did each feature contribute
    # to this prediction?" without needing the full SHAP library.

    importances = model_data['importances'].set_index('feature')['importance'].to_dict()

    # For each feature, calculate a "risk signal": how much does this
    # feature push the asset towards High risk?
    # Range 0.0 (low risk signal) to 1.0 (high risk signal)
    feature_values = {
        'age_years':              age_years,
        'days_since_maintenance': days_since,
        'warranty_expired':       warranty_expired,
        'condition_encoded':      condition_enc,
        'depreciation_rate':      dep_rate,
        'purchase_cost':          purchase_cost,
        'value_ratio':            value_ratio,
        'status_encoded':         status_enc
    }

    # Normalise signals: higher is more risky
    risk_signals = {
        'age_years':              min(age_years / 10.0, 1.0),
        'days_since_maintenance': min(days_since / 999.0, 1.0),
        'warranty_expired':       float(warranty_expired),
        'condition_encoded':      (2 - condition_enc) / 2.0,   # Poor=1.0, Good=0.0
        'depreciation_rate':      min(dep_rate / 0.3, 1.0),
        'purchase_cost':          min(purchase_cost / 15000.0, 1.0),
        'value_ratio':            1.0 - min(value_ratio, 1.0),  # low value = high risk
        'status_encoded':         min(status_enc / 3.0, 1.0),
    }

    # Weight signals by feature importance
    contributions = {}
    for feat in feature_names:
        contributions[feat] = round(importances.get(feat, 0) * risk_signals.get(feat, 0), 4)

    # Sort by contribution (highest first)
    sorted_contribs = dict(sorted(contributions.items(), key=lambda x: x[1], reverse=True))

    # ── Build plain-English explanation ───────────────────────────────────
    explanation = []

    # Friendly feature labels
    labels = {
        'age_years':              f'Asset age ({age_years:.1f} years)',
        'days_since_maintenance': f'Days since last maintenance ({days_since if days_since < 999 else "never maintained"})',
        'warranty_expired':       f'Warranty status ({"expired" if warranty_expired else "still valid"})',
        'condition_encoded':      f'Asset condition ({asset_row.get("condition","Unknown")})',
        'depreciation_rate':      f'Depreciation rate ({dep_rate*100:.0f}% per year)',
        'purchase_cost':          f'Purchase cost (£{purchase_cost:,.0f})',
        'value_ratio':            f'Current value retention ({value_ratio*100:.0f}% of original)',
        'status_encoded':         f'Asset status ({asset_row.get("status","Unknown")})',
    }

    # Take the top 4 contributing factors
    top_factors = list(sorted_contribs.keys())[:4]
    for feat in top_factors:
        if contributions[feat] > 0.001:
            explanation.append(f"• {labels[feat]}")

    if not explanation:
        explanation.append("• No dominant risk factors identified — asset appears low risk overall.")

    return risk_level, confidence, explanation, sorted_contribs


# ════════════════════════════════════════════════════════════════════════════
# STEP 5: GET GLOBAL FEATURE IMPORTANCE
# ════════════════════════════════════════════════════════════════════════════

def get_feature_importance(model_data):
    """
    Returns a dataframe showing which features matter most
    across ALL assets (global importance, not per-asset).

    Plain English: If 'age_years' has importance 0.35, it means
    the model relies on asset age for 35% of its decisions overall.
    """
    imp_df = model_data['importances'].copy()

    # Make feature names human-readable
    friendly = {
        'age_years':              'Asset Age (years)',
        'days_since_maintenance': 'Days Since Last Maintenance',
        'warranty_expired':       'Warranty Expired',
        'condition_encoded':      'Asset Condition',
        'depreciation_rate':      'Annual Depreciation Rate',
        'purchase_cost':          'Original Purchase Cost',
        'value_ratio':            'Current Value Retention',
        'status_encoded':         'Asset Status',
    }
    imp_df['Feature'] = imp_df['feature'].map(friendly)
    imp_df['Importance (%)'] = (imp_df['importance'] * 100).round(1)
    return imp_df[['Feature', 'Importance (%)']].reset_index(drop=True)


# ════════════════════════════════════════════════════════════════════════════
# STEP 6: PREDICT ALL ASSETS
# ════════════════════════════════════════════════════════════════════════════

def predict_all_assets(model_data):
    """
    Runs prediction on all 100 assets and returns a dataframe
    with ML-predicted risk, confidence, and top reason.
    Useful for the dashboard tab in the app.
    """
    conn = sqlite3.connect(DB_FILE)
    df   = pd.read_sql_query("SELECT * FROM assets", conn)
    conn.close()

    results = []
    for _, row in df.iterrows():
        risk, conf, explanation, _ = predict_asset_risk(row.to_dict(), model_data)
        results.append({
            'Asset ID':       row['asset_id'],
            'Asset Name':     row['asset_name'],
            'Category':       row['category'],
            'Location':       row['location'],
            'Condition':      row['condition'],
            'ML Risk':        risk,
            'Confidence':     f"{conf*100:.0f}%",
            'Rule Risk':      row['risk_level'],
            'Match':          '✅' if risk == row['risk_level'] else '⚠️',
            'Top Reason':     explanation[0] if explanation else '',
        })

    return pd.DataFrame(results)


# ════════════════════════════════════════════════════════════════════════════
# RUN DIRECTLY: python ml_model.py
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Training ML Risk Prediction Model")
    print("=" * 60)
    model_data = train_model()
    print("\n" + "=" * 60)
    print("  Testing on first 3 assets")
    print("=" * 60)

    conn = sqlite3.connect(DB_FILE)
    df   = pd.read_sql_query("SELECT * FROM assets LIMIT 3", conn)
    conn.close()

    for _, row in df.iterrows():
        risk, conf, explanation, contribs = predict_asset_risk(
            row.to_dict(), model_data
        )
        print(f"\nAsset: {row['asset_name']} ({row['category']})")
        print(f"  Rule-based risk:  {row['risk_level']}")
        print(f"  ML predicted:     {risk}  (confidence: {conf*100:.0f}%)")
        print(f"  Top reasons:")
        for e in explanation:
            print(f"    {e}")

    print("\n  Global Feature Importance:")
    print(get_feature_importance(model_data).to_string(index=False))
    print("\n  Done! Model saved to random_forest_model.pkl")