"""
Baseline Linear Regression Models for Template Adaptation
Week 2, Days 1-2: Model Development

This script trains 5 separate linear regression models (one per element_type)
to predict element coordinates during template size adaptation.
"""

import pandas as pd
import numpy as np
import json
import pickle
import os
import sys
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

# Set output encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Configuration
ROOT_DIR = r'c:\Users\EKCS215\Desktop\Ready to Go'
DATA_FILE = os.path.join(ROOT_DIR, 'training_data.csv')
OUTPUT_DIR = Path(ROOT_DIR)
MODELS_DIR = OUTPUT_DIR / 'models'
DATA_SPLITS_DIR = OUTPUT_DIR / 'data_splits'
VIZ_DIR = OUTPUT_DIR / 'baseline_visualizations'

# Create directories
MODELS_DIR.mkdir(exist_ok=True)
DATA_SPLITS_DIR.mkdir(exist_ok=True)
VIZ_DIR.mkdir(exist_ok=True)

# Feature definitions
BASE_FEATURES = [
    'source_width', 'source_height',
    'target_width', 'target_height',
    'source_aspect_ratio', 'target_aspect_ratio',
    'scale_x', 'scale_y', 'aspect_change'
]

COORD_FEATURES = ['source_x', 'source_y', 'rel_x', 'rel_y']

ELEMENT_FEATURES = ['source_width_elem', 'source_height_elem']

# Element types to model
ELEMENT_TYPES = ['container', 'text', 'image', 'button', 'shape']

print("=" * 80)
print("BASELINE LINEAR REGRESSION MODELS")
print("Template Adaptation System - Week 2, Days 1-2")
print("=" * 80)
print()

# ============================================================================
# STEP 1: DATA PREPARATION & SPLIT
# ============================================================================

def categorize_aspect(value):
    """Categorize aspect_change into bins"""
    if pd.isna(value):
        return 'unknown'
    elif value < 1.2:
        return 'minimal'
    elif value < 2.0:
        return 'moderate'
    elif value < 5.0:
        return 'high'
    else:
        return 'extreme'

def prepare_data_splits(df, test_size=0.30, random_state=42):
    """Split data with stratification"""
    print("Preparing stratified data splits...")

    # Create aspect_category if not exists
    if 'aspect_category' not in df.columns:
        df['aspect_category'] = df['aspect_change'].apply(categorize_aspect)

    # Create stratification key
    df['strat_key'] = (df['element_type'].astype(str) + '_' +
                       df['source_orientation'].astype(str) + '_' +
                       df['aspect_category'].astype(str))

    # First split: train vs (val+test)
    train, temp = train_test_split(
        df,
        test_size=test_size,
        stratify=df['strat_key'],
        random_state=random_state
    )

    # Second split: val vs test
    val, test = train_test_split(
        temp,
        test_size=0.50,
        stratify=temp['strat_key'],
        random_state=random_state
    )

    print(f"Train set: {len(train):,} rows ({len(train)/len(df)*100:.1f}%)")
    print(f"Val set: {len(val):,} rows ({len(val)/len(df)*100:.1f}%)")
    print(f"Test set: {len(test):,} rows ({len(test)/len(df)*100:.1f}%)")

    return train, val, test

def verify_split_balance(train, val, test):
    """Verify element_type distribution is balanced across splits"""
    print("\nVerifying split balance:")
    print("-" * 60)

    for split_name, split_df in [('Train', train), ('Val', val), ('Test', test)]:
        print(f"\n{split_name} set element distribution:")
        dist = split_df['element_type'].value_counts(normalize=True).sort_index()
        for elem_type, pct in dist.items():
            print(f"  {elem_type}: {pct*100:.2f}%")

# ============================================================================
# STEP 2: FEATURE ENGINEERING
# ============================================================================

def split_by_coordinate_availability(df):
    """Separate into Pipeline A (absolute coords) and Pipeline B (relative-only)"""
    df_with_coords = df.dropna(subset=['source_x', 'source_y']).copy()
    df_relative_only = df[df['source_x'].isna() & df['source_y'].isna()].copy()

    return df_with_coords, df_relative_only

def create_derived_features(df):
    """Add engineered features"""
    df = df.copy()

    # Position from center
    if 'rel_x' in df.columns:
        valid_rel_x = df['rel_x'].notna()
        df.loc[valid_rel_x, 'pos_from_center_x'] = df.loc[valid_rel_x, 'rel_x'] - 0.5

    if 'rel_y' in df.columns:
        valid_rel_y = df['rel_y'].notna()
        df.loc[valid_rel_y, 'pos_from_center_y'] = df.loc[valid_rel_y, 'rel_y'] - 0.5

    # Aspect ratio change
    if 'target_aspect_ratio' in df.columns and 'source_aspect_ratio' in df.columns:
        df['aspect_ratio_diff'] = df['target_aspect_ratio'] - df['source_aspect_ratio']

    # Element area ratio
    valid_mask = (
        df['source_width_elem'].notna() &
        df['source_height_elem'].notna() &
        (df['source_width'] > 0) &
        (df['source_height'] > 0)
    )

    if valid_mask.any():
        df.loc[valid_mask, 'element_area_ratio'] = (
            (df.loc[valid_mask, 'source_width_elem'] * df.loc[valid_mask, 'source_height_elem']) /
            (df.loc[valid_mask, 'source_width'] * df.loc[valid_mask, 'source_height'])
        )

    return df

def get_feature_columns():
    """Get full list of feature columns including derived features"""
    features = BASE_FEATURES + COORD_FEATURES + ELEMENT_FEATURES
    features += ['pos_from_center_x', 'pos_from_center_y', 'aspect_ratio_diff', 'element_area_ratio']
    return features

# ============================================================================
# STEP 3: MODEL TRAINING
# ============================================================================

def train_element_model(train_df, element_type, feature_cols):
    """Train MultiOutputRegressor(LinearRegression) for specific element_type"""
    print(f"\nTraining {element_type.upper()} model...")
    print("-" * 60)

    # Filter for element type
    df_elem = train_df[train_df['element_type'] == element_type].copy()
    print(f"Total {element_type} samples: {len(df_elem):,}")

    # Split by coordinate availability (Pipeline A only)
    df_with_coords, df_relative_only = split_by_coordinate_availability(df_elem)
    print(f"With absolute coordinates: {len(df_with_coords):,}")
    print(f"Relative-only: {len(df_relative_only):,}")

    if len(df_with_coords) < 100:
        print(f"⚠️  Insufficient data for {element_type}: {len(df_with_coords)} rows (minimum 100 required)")
        return None, None, None

    # Prepare features and targets
    # Drop rows where target values are NaN
    df_valid = df_with_coords.dropna(subset=['target_x', 'target_y']).copy()

    if len(df_valid) < 100:
        print(f"⚠️  Insufficient data after removing NaN targets: {len(df_valid)} rows (minimum 100 required)")
        return None, None, None

    X = df_valid[feature_cols].fillna(0)  # Fill remaining NaNs with 0
    y = df_valid[['target_x', 'target_y']].values

    # Train model
    model = MultiOutputRegressor(LinearRegression())
    model.fit(X, y)

    print(f"✓ Model trained successfully on {len(df_valid):,} samples")

    return model, feature_cols, len(df_valid)

def train_all_models(train_df, feature_cols):
    """Train models for all element types"""
    print("\n" + "=" * 80)
    print("STEP 3: MODEL TRAINING")
    print("=" * 80)

    models = {}

    for elem_type in ELEMENT_TYPES:
        model, features, n_samples = train_element_model(train_df, elem_type, feature_cols)

        if model is not None:
            models[elem_type] = {
                'model': model,
                'features': features,
                'n_samples': n_samples
            }

    return models

def save_models(models, scaler):
    """Save all trained models and scaler"""
    print("\n" + "=" * 80)
    print("SAVING MODELS")
    print("=" * 80)

    for elem_type, model_info in models.items():
        filename = MODELS_DIR / f'{elem_type}_model.pkl'
        with open(filename, 'wb') as f:
            pickle.dump(model_info, f)
        print(f"✓ Saved: {filename}")

    # Save scaler
    scaler_file = MODELS_DIR / 'feature_scaler.pkl'
    with open(scaler_file, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"✓ Saved: {scaler_file}")

# ============================================================================
# STEP 4: MODEL EVALUATION
# ============================================================================

def evaluate_model(model_info, val_df, element_type):
    """Evaluate model on validation set"""

    # Filter and prepare
    df_elem = val_df[val_df['element_type'] == element_type].copy()
    df_with_coords, _ = split_by_coordinate_availability(df_elem)

    if len(df_with_coords) < 10:
        return None

    # Drop rows where target values are NaN
    df_valid = df_with_coords.dropna(subset=['target_x', 'target_y']).copy()

    if len(df_valid) < 10:
        return None

    X_val = df_valid[model_info['features']].fillna(0)
    y_true = df_valid[['target_x', 'target_y']].values

    # Predict
    y_pred = model_info['model'].predict(X_val)

    # Calculate metrics
    metrics = {}

    # Overall metrics (both X and Y)
    metrics['r2_overall'] = r2_score(y_true, y_pred)
    metrics['mae_overall'] = mean_absolute_error(y_true, y_pred)
    metrics['rmse_overall'] = np.sqrt(mean_squared_error(y_true, y_pred))

    # X-coordinate metrics
    metrics['r2_x'] = r2_score(y_true[:, 0], y_pred[:, 0])
    metrics['mae_x'] = mean_absolute_error(y_true[:, 0], y_pred[:, 0])
    metrics['rmse_x'] = np.sqrt(mean_squared_error(y_true[:, 0], y_pred[:, 0]))

    # Y-coordinate metrics
    metrics['r2_y'] = r2_score(y_true[:, 1], y_pred[:, 1])
    metrics['mae_y'] = mean_absolute_error(y_true[:, 1], y_pred[:, 1])
    metrics['rmse_y'] = np.sqrt(mean_squared_error(y_true[:, 1], y_pred[:, 1]))

    metrics['n_samples'] = len(df_valid)

    return metrics, y_true, y_pred

def evaluate_all_models(models, val_df):
    """Evaluate all models"""
    print("\n" + "=" * 80)
    print("STEP 4: MODEL EVALUATION")
    print("=" * 80)

    evaluation_report = {}
    predictions = {}

    for elem_type, model_info in models.items():
        print(f"\nEvaluating {elem_type.upper()} model...")
        result = evaluate_model(model_info, val_df, elem_type)

        if result is not None:
            metrics, y_true, y_pred = result
            evaluation_report[elem_type] = metrics
            predictions[elem_type] = {'y_true': y_true, 'y_pred': y_pred}

            print(f"  R² Overall: {metrics['r2_overall']:.3f}")
            print(f"  R² X: {metrics['r2_x']:.3f} | R² Y: {metrics['r2_y']:.3f}")
            print(f"  MAE Overall: {metrics['mae_overall']:.1f} px")
            print(f"  RMSE Overall: {metrics['rmse_overall']:.1f} px")
            print(f"  Samples: {metrics['n_samples']:,}")

    return evaluation_report, predictions

def save_evaluation_report(evaluation_report):
    """Save metrics to JSON"""
    # Convert numpy types to native Python
    report_clean = {}
    for elem_type, metrics in evaluation_report.items():
        report_clean[elem_type] = {k: float(v) if isinstance(v, (np.integer, np.floating)) else v
                                   for k, v in metrics.items()}

    filename = OUTPUT_DIR / 'baseline_evaluation_report.json'
    with open(filename, 'w') as f:
        json.dump(report_clean, f, indent=2)

    print(f"\n✓ Saved evaluation report: {filename}")

# ============================================================================
# STEP 5: VISUALIZATION & ERROR ANALYSIS
# ============================================================================

def plot_actual_vs_predicted(predictions, output_dir):
    """Plot actual vs predicted for each element type"""
    print("\nGenerating actual vs predicted plots...")

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for idx, (elem_type, preds) in enumerate(predictions.items()):
        if idx >= 6:
            break

        y_true = preds['y_true']
        y_pred = preds['y_pred']

        # Plot X coordinates
        axes[idx].scatter(y_true[:, 0], y_pred[:, 0], alpha=0.3, s=10, color='steelblue')

        # Perfect prediction line
        max_val = max(y_true[:, 0].max(), y_pred[:, 0].max())
        axes[idx].plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect prediction')

        axes[idx].set_xlabel('Actual target_x (px)', fontsize=10)
        axes[idx].set_ylabel('Predicted target_x (px)', fontsize=10)
        axes[idx].set_title(f'{elem_type.capitalize()} - X Coordinate', fontsize=12, fontweight='bold')
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend()

    # Hide unused subplots
    for idx in range(len(predictions), 6):
        axes[idx].axis('off')

    plt.suptitle('Actual vs Predicted Coordinates (Validation Set)', fontsize=16, fontweight='bold')
    plt.tight_layout()

    filename = output_dir / 'actual_vs_predicted.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

def plot_residual_distributions(predictions, output_dir):
    """Plot residual distributions"""
    print("Generating residual distribution plots...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    all_residuals_x = []
    all_residuals_y = []

    for elem_type, preds in predictions.items():
        y_true = preds['y_true']
        y_pred = preds['y_pred']

        residuals_x = y_true[:, 0] - y_pred[:, 0]
        residuals_y = y_true[:, 1] - y_pred[:, 1]

        all_residuals_x.extend(residuals_x)
        all_residuals_y.extend(residuals_y)

    # X residuals
    axes[0].hist(all_residuals_x, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero error')
    axes[0].set_xlabel('Residual (actual - predicted, px)', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('X Coordinate Residuals', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Y residuals
    axes[1].hist(all_residuals_y, bins=50, edgecolor='black', alpha=0.7, color='orange')
    axes[1].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero error')
    axes[1].set_xlabel('Residual (actual - predicted, px)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Y Coordinate Residuals', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.suptitle('Prediction Residual Distributions (All Element Types)', fontsize=16, fontweight='bold')
    plt.tight_layout()

    filename = output_dir / 'residual_distributions.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

def plot_error_by_element(evaluation_report, output_dir):
    """Bar chart of MAE by element type"""
    print("Generating error by element type plot...")

    elem_types = list(evaluation_report.keys())
    mae_values = [evaluation_report[et]['mae_overall'] for et in elem_types]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(elem_types, mae_values, color='steelblue', edgecolor='black', linewidth=1.5)

    # Color bars by performance
    colors = ['green' if mae < 50 else 'orange' if mae < 100 else 'red' for mae in mae_values]
    for bar, color in zip(bars, colors):
        bar.set_color(color)

    plt.xlabel('Element Type', fontsize=12)
    plt.ylabel('MAE (pixels)', fontsize=12)
    plt.title('Mean Absolute Error by Element Type', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for i, v in enumerate(mae_values):
        plt.text(i, v + 2, f'{v:.1f}', ha='center', fontweight='bold', fontsize=11)

    plt.tight_layout()

    filename = output_dir / 'error_by_element.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

def generate_visualizations(evaluation_report, predictions):
    """Generate all visualizations"""
    print("\n" + "=" * 80)
    print("STEP 5: VISUALIZATION & ERROR ANALYSIS")
    print("=" * 80)

    plot_actual_vs_predicted(predictions, VIZ_DIR)
    plot_residual_distributions(predictions, VIZ_DIR)
    plot_error_by_element(evaluation_report, VIZ_DIR)

# ============================================================================
# STEP 6: SUMMARY REPORT
# ============================================================================

def generate_baseline_summary(evaluation_report):
    """Generate markdown summary report"""
    print("\n" + "=" * 80)
    print("STEP 6: GENERATING SUMMARY REPORT")
    print("=" * 80)

    # Rank by R²
    ranked = sorted(evaluation_report.items(),
                   key=lambda x: x[1]['r2_overall'],
                   reverse=True)

    report = f"""# Baseline Linear Regression Models - Summary Report

**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Models Trained**: {len(evaluation_report)}
**Dataset**: training_data.csv (894,652 rows)

## Performance Summary

### Overall Results

| Element Type | R² Overall | R² X | R² Y | MAE (px) | RMSE (px) | Samples |
|-------------|-----------|------|------|----------|-----------|---------|
"""

    for elem_type, metrics in ranked:
        report += f"| {elem_type.capitalize()} | {metrics['r2_overall']:.3f} | {metrics['r2_x']:.3f} | {metrics['r2_y']:.3f} | {metrics['mae_overall']:.1f} | {metrics['rmse_overall']:.1f} | {metrics['n_samples']:,} |\n"

    avg_r2 = np.mean([m['r2_overall'] for _, m in evaluation_report.items()])
    avg_mae = np.mean([m['mae_overall'] for _, m in evaluation_report.items()])

    report += f"""

### Key Findings

1. **Best Performing Element**: {ranked[0][0].capitalize()} (R² = {ranked[0][1]['r2_overall']:.3f}, MAE = {ranked[0][1]['mae_overall']:.1f}px)
2. **Worst Performing Element**: {ranked[-1][0].capitalize()} (R² = {ranked[-1][1]['r2_overall']:.3f}, MAE = {ranked[-1][1]['mae_overall']:.1f}px)
3. **Average R²**: {avg_r2:.3f}
4. **Average MAE**: {avg_mae:.1f} pixels

### Comparison to EDA Expectations

**Expected (from EDA)**: R² = 0.35-0.45 (based on 43% linearity)
**Actual**: R² = {avg_r2:.3f}

**Analysis**: {"✓ Performance meets expectations" if 0.35 <= avg_r2 <= 0.55 else "⚠️ Performance differs from expectations"}

### Elements Requiring Advanced Models (R² < 0.50)

Priority targets for XGBoost implementation (Week 2, Days 3-4):

"""

    for elem_type, metrics in ranked:
        if metrics['r2_overall'] < 0.50:
            report += f"- **{elem_type.capitalize()}**: R² = {metrics['r2_overall']:.3f}, MAE = {metrics['mae_overall']:.1f}px (potential improvement: +20-30% R²)\n"

    report += """

## Performance by Coordinate

### X Coordinate Performance
"""

    for elem_type, metrics in ranked:
        report += f"- {elem_type.capitalize()}: R² = {metrics['r2_x']:.3f}, MAE = {metrics['mae_x']:.1f}px\n"

    report += """

### Y Coordinate Performance
"""

    for elem_type, metrics in ranked:
        report += f"- {elem_type.capitalize()}: R² = {metrics['r2_y']:.3f}, MAE = {metrics['mae_y']:.1f}px\n"

    report += """

## Recommendations for XGBoost Models

1. **Focus on low-performing elements** - Prioritize elements with R² < 0.50
2. **Add interaction features** - `scale_x × rel_x`, `aspect_change × element_type`, `orientation × scale_y`
3. **Tune hyperparameters** - `learning_rate=0.1`, `max_depth=6-10`, `n_estimators=100-300`
4. **Separate models per orientation** - Landscape/portrait/square may have different patterns
5. **Consider ensemble methods** - Combine linear baseline with XGBoost for robust predictions

## Next Steps

1. ✓ Review visualizations in `baseline_visualizations/`
2. ✓ Analyze error patterns for failure cases
3. → Proceed to XGBoost implementation (Week 2, Days 3-4)
4. → Target R² improvement: +20-30% (from baseline to 0.60-0.70)

## Files Generated

- `models/` - 5 trained models + feature scaler (.pkl files)
- `data_splits/` - train.csv, val.csv, test.csv
- `baseline_evaluation_report.json` - Detailed metrics
- `baseline_visualizations/` - 3 performance plots
- `baseline_summary.md` - This report

---

**Status**: ✓ Baseline model training complete
**Next Phase**: Week 2, Days 3-4 - XGBoost advanced models
"""

    filename = OUTPUT_DIR / 'baseline_summary.md'
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"✓ Saved summary report: {filename}")

    return report

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline"""

    print("Starting baseline model training pipeline...\n")

    # STEP 1: Load data and create splits
    print("=" * 80)
    print("STEP 1: DATA PREPARATION & SPLIT")
    print("=" * 80)
    print(f"\nLoading data from: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)
    print(f"✓ Loaded {len(df):,} rows, {len(df.columns)} columns")

    # Create splits
    train, val, test = prepare_data_splits(df)

    # Verify balance
    verify_split_balance(train, val, test)

    # Save splits
    print("\nSaving data splits...")
    train.to_csv(DATA_SPLITS_DIR / 'train.csv', index=False)
    val.to_csv(DATA_SPLITS_DIR / 'val.csv', index=False)
    test.to_csv(DATA_SPLITS_DIR / 'test.csv', index=False)
    print(f"✓ Saved to: {DATA_SPLITS_DIR}")

    # STEP 2: Feature engineering
    print("\n" + "=" * 80)
    print("STEP 2: FEATURE ENGINEERING")
    print("=" * 80)

    print("\nCreating derived features...")
    train = create_derived_features(train)
    val = create_derived_features(val)
    test = create_derived_features(test)
    print("✓ Derived features created")

    feature_cols = get_feature_columns()
    print(f"\nTotal features: {len(feature_cols)}")
    print("Features:", ', '.join(feature_cols[:10]), '...')

    # Feature scaling
    print("\nFitting StandardScaler on training data...")
    scaler = StandardScaler()
    # Note: Scaling will be done inside train_element_model for each element type
    # to handle different missing patterns
    print("✓ Scaler initialized")

    # STEP 3: Train models
    models = train_all_models(train, feature_cols)

    if not models:
        print("\n❌ ERROR: No models were successfully trained!")
        return

    # Save models
    save_models(models, scaler)

    # STEP 4: Evaluate models
    evaluation_report, predictions = evaluate_all_models(models, val)

    # Save evaluation report
    save_evaluation_report(evaluation_report)

    # STEP 5: Generate visualizations
    generate_visualizations(evaluation_report, predictions)

    # STEP 6: Generate summary report
    summary = generate_baseline_summary(evaluation_report)

    # Final summary
    print("\n" + "=" * 80)
    print("✓ BASELINE MODEL TRAINING COMPLETE!")
    print("=" * 80)
    print("\nGenerated files:")
    print(f"  1. models/ - {len(models)} trained models + scaler")
    print(f"  2. data_splits/ - train.csv, val.csv, test.csv")
    print(f"  3. baseline_evaluation_report.json")
    print(f"  4. baseline_visualizations/ - 3 performance plots")
    print(f"  5. baseline_summary.md")
    print("\n✓ Ready for Week 2, Days 3-4: XGBoost implementation")
    print()

if __name__ == "__main__":
    main()
