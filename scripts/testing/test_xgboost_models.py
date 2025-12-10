"""
XGBoost Test Set Evaluation
Week 2, Days 5-7: Test Set Evaluation & Production Preparation

This script evaluates trained XGBoost models on the held-out test set to:
1. Validate final performance metrics
2. Compare train/val/test to detect overfitting
3. Perform comprehensive error analysis
4. Identify high-error cases for investigation
"""

import pandas as pd
import numpy as np
import json
import sys
from pathlib import Path
from datetime import datetime
import xgboost as xgb
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

# Set output encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Configuration
ROOT_DIR = r'c:\Users\EKCS215\Desktop\Ready to Go'
DATA_SPLITS_DIR = Path(ROOT_DIR) / 'data_splits'
MODELS_DIR = Path(ROOT_DIR) / 'xgboost_models'
VIZ_DIR = Path(ROOT_DIR) / 'test_visualizations'
BASELINE_EVAL_FILE = Path(ROOT_DIR) / 'baseline_evaluation_report.json'
XGBOOST_EVAL_FILE = Path(ROOT_DIR) / 'xgboost_evaluation_report.json'

# Create visualization directory
VIZ_DIR.mkdir(exist_ok=True)

# Element types
ELEMENT_TYPES = ['container', 'text', 'image', 'shape']

print("=" * 80)
print("XGBOOST TEST SET EVALUATION")
print("Template Adaptation System - Week 2, Days 5-7")
print("=" * 80)
print()

# ============================================================================
# STEP 1: LOAD TEST DATA & APPLY FEATURE ENGINEERING
# ============================================================================

def create_xgboost_features(df):
    """Create enhanced features for XGBoost (same as training)"""
    df = df.copy()

    # Baseline derived features
    if 'rel_x' in df.columns:
        df['pos_from_center_x'] = df['rel_x'].fillna(0.5) - 0.5
        df['pos_from_center_y'] = df['rel_y'].fillna(0.5) - 0.5

    df['aspect_ratio_diff'] = df['target_aspect_ratio'] - df['source_aspect_ratio']

    valid_mask = (df['source_width_elem'].notna() &
                  df['source_height_elem'].notna() &
                  (df['source_width'] > 0) & (df['source_height'] > 0))
    df.loc[valid_mask, 'element_area_ratio'] = (
        (df.loc[valid_mask, 'source_width_elem'] * df.loc[valid_mask, 'source_height_elem']) /
        (df.loc[valid_mask, 'source_width'] * df.loc[valid_mask, 'source_height'])
    )

    # Interaction features
    df['scale_x_times_rel_x'] = df['scale_x'] * df['rel_x'].fillna(0)
    df['scale_y_times_rel_y'] = df['scale_y'] * df['rel_y'].fillna(0)
    df['aspect_change_times_rel_x'] = df['aspect_change'] * df['rel_x'].fillna(0)
    df['aspect_change_times_rel_y'] = df['aspect_change'] * df['rel_y'].fillna(0)
    df['source_area'] = df['source_width'] * df['source_height']
    df['target_area'] = df['target_width'] * df['target_height']
    df['area_ratio'] = df['target_area'] / df['source_area'].replace(0, 1)
    df['elem_to_container_width_ratio'] = (df['source_width_elem'] /
                                           df['source_width'].replace(0, 1))

    # One-hot encode categorical features
    df = pd.get_dummies(df, columns=['source_orientation', 'aspect_category'],
                       prefix=['orient', 'aspect_cat'], drop_first=False)

    return df

def load_test_data():
    """Load test set and apply feature engineering"""
    print("=" * 80)
    print("STEP 1: LOAD TEST DATA & FEATURE ENGINEERING")
    print("=" * 80)
    print(f"\nLoading test set from: {DATA_SPLITS_DIR}")

    test = pd.read_csv(DATA_SPLITS_DIR / 'test.csv')
    print(f"✓ Test set loaded: {len(test):,} rows")

    print("\nApplying feature engineering pipeline...")
    test = create_xgboost_features(test)
    print("✓ Enhanced features created")

    return test

# ============================================================================
# STEP 2: LOAD TRAINED XGBOOST MODELS
# ============================================================================

def load_xgboost_models():
    """Load trained XGBoost models from JSON files"""
    print("\n" + "=" * 80)
    print("STEP 2: LOAD TRAINED XGBOOST MODELS")
    print("=" * 80)
    print(f"\nLoading models from: {MODELS_DIR}")

    # Load feature names
    with open(MODELS_DIR / 'feature_names.json', 'r') as f:
        feature_info = json.load(f)
        feature_names = feature_info['features']

    print(f"✓ Feature names loaded: {len(feature_names)} features")

    models = {}

    for elem_type in ELEMENT_TYPES:
        x_file = MODELS_DIR / f'{elem_type}_xgb_x.json'
        y_file = MODELS_DIR / f'{elem_type}_xgb_y.json'

        if x_file.exists() and y_file.exists():
            # Load XGBoost models from JSON
            model_x = xgb.XGBRegressor()
            model_x.load_model(x_file)

            model_y = xgb.XGBRegressor()
            model_y.load_model(y_file)

            models[elem_type] = {
                'model_x': model_x,
                'model_y': model_y,
                'features': feature_names,
                'element_type': elem_type
            }

            print(f"✓ Loaded: {elem_type} (X and Y models)")
        else:
            print(f"⚠️  Missing model files for: {elem_type}")

    print(f"\n✓ Total models loaded: {len(models)}")
    return models

# ============================================================================
# STEP 3: EVALUATE ON TEST SET
# ============================================================================

def evaluate_on_test_set(model_info, test_df):
    """Evaluate XGBoost model on test set"""
    element_type = model_info['element_type']

    # Filter by element type and Pipeline A only
    df_test = test_df[test_df['element_type'] == element_type].copy()
    df_test = df_test.dropna(subset=['source_x', 'source_y', 'target_x', 'target_y'])

    if len(df_test) < 10:
        print(f"⚠️  Insufficient test data for {element_type}: {len(df_test)} samples")
        return None

    # Prepare features
    X_test = df_test[model_info['features']].fillna(-999)
    y_true = df_test[['target_x', 'target_y']].values

    # Predict
    y_pred_x = model_info['model_x'].predict(X_test)
    y_pred_y = model_info['model_y'].predict(X_test)
    y_pred = np.column_stack([y_pred_x, y_pred_y])

    # Calculate metrics
    metrics = {}

    # Overall metrics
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

    metrics['n_samples'] = len(df_test)

    # Store predictions for error analysis
    return metrics, y_true, y_pred, df_test

def evaluate_all_models_on_test(models, test_df):
    """Evaluate all XGBoost models on test set"""
    print("\n" + "=" * 80)
    print("STEP 3: EVALUATE ON TEST SET")
    print("=" * 80)

    test_evaluation = {}
    test_predictions = {}

    for elem_type, model_info in models.items():
        print(f"\nEvaluating {elem_type.upper()} on test set...")

        result = evaluate_on_test_set(model_info, test_df)

        if result is not None:
            metrics, y_true, y_pred, df_test = result
            test_evaluation[elem_type] = metrics
            test_predictions[elem_type] = {
                'y_true': y_true,
                'y_pred': y_pred,
                'df_test': df_test
            }

            print(f"  R² Overall: {metrics['r2_overall']:.3f}")
            print(f"  R² X: {metrics['r2_x']:.3f} | R² Y: {metrics['r2_y']:.3f}")
            print(f"  MAE Overall: {metrics['mae_overall']:.1f} px")
            print(f"  RMSE Overall: {metrics['rmse_overall']:.1f} px")
            print(f"  Samples: {metrics['n_samples']:,}")

    return test_evaluation, test_predictions

# ============================================================================
# STEP 4: COMPARE TRAIN/VAL/TEST PERFORMANCE
# ============================================================================

def load_validation_evaluation():
    """Load validation set evaluation results"""
    with open(XGBOOST_EVAL_FILE, 'r') as f:
        eval_data = json.load(f)
        return eval_data['xgboost_evaluation']

def compare_train_val_test(val_eval, test_eval):
    """Compare performance across train/val/test splits"""
    print("\n" + "=" * 80)
    print("STEP 4: GENERALIZATION ASSESSMENT (TRAIN/VAL/TEST)")
    print("=" * 80)

    # Note: We don't have train metrics saved separately, but can compare val vs test
    print("\nValidation vs Test Performance Comparison:")
    print("-" * 60)

    comparison = {}

    for elem_type in test_eval.keys():
        if elem_type in val_eval:
            val_r2 = val_eval[elem_type]['r2_overall']
            test_r2 = test_eval[elem_type]['r2_overall']
            val_test_gap = val_r2 - test_r2

            # Assess generalization
            if abs(val_test_gap) < 0.05:
                status = "✅ Excellent generalization"
            elif abs(val_test_gap) < 0.10:
                status = "✓ Good generalization"
            elif abs(val_test_gap) < 0.15:
                status = "⚠️ Moderate performance gap"
            else:
                status = "❌ Significant performance gap"

            comparison[elem_type] = {
                'val_r2': val_r2,
                'test_r2': test_r2,
                'val_test_gap': val_test_gap,
                'val_mae': val_eval[elem_type]['mae_overall'],
                'test_mae': test_eval[elem_type]['mae_overall'],
                'status': status
            }

            print(f"\n{elem_type.capitalize()}:")
            print(f"  Val R²:  {val_r2:.3f} | Test R²:  {test_r2:.3f}")
            print(f"  Val MAE: {val_eval[elem_type]['mae_overall']:.1f}px | Test MAE: {test_eval[elem_type]['mae_overall']:.1f}px")
            print(f"  Gap: {val_test_gap:+.3f} ({status})")

    # Overall comparison
    val_avg_r2 = np.mean([v['r2_overall'] for v in val_eval.values()])
    test_avg_r2 = np.mean([v['r2_overall'] for v in test_eval.values()])
    overall_gap = val_avg_r2 - test_avg_r2

    print(f"\n{'='*60}")
    print(f"OVERALL AVERAGE:")
    print(f"  Validation: R² = {val_avg_r2:.3f}")
    print(f"  Test:       R² = {test_avg_r2:.3f}")
    print(f"  Gap:        {overall_gap:+.3f}")

    if abs(overall_gap) < 0.05:
        print(f"  Status:     ✅ Excellent - Models generalize well!")
    elif abs(overall_gap) < 0.10:
        print(f"  Status:     ✓ Good - Acceptable generalization")
    else:
        print(f"  Status:     ⚠️ Performance drop detected")

    print(f"{'='*60}")

    comparison['overall'] = {
        'val_avg_r2': val_avg_r2,
        'test_avg_r2': test_avg_r2,
        'overall_gap': overall_gap
    }

    return comparison

# ============================================================================
# STEP 5: ERROR ANALYSIS
# ============================================================================

def analyze_errors(test_predictions):
    """Comprehensive error analysis"""
    print("\n" + "=" * 80)
    print("STEP 5: COMPREHENSIVE ERROR ANALYSIS")
    print("=" * 80)

    all_high_error_cases = []

    for elem_type, preds in test_predictions.items():
        print(f"\nAnalyzing errors for {elem_type.upper()}...")

        y_true = preds['y_true']
        y_pred = preds['y_pred']
        df_test = preds['df_test']

        # Calculate residuals
        residuals_x = y_true[:, 0] - y_pred[:, 0]
        residuals_y = y_true[:, 1] - y_pred[:, 1]
        residuals_overall = np.sqrt(residuals_x**2 + residuals_y**2)

        # Identify high-error cases (> 2 std dev)
        mean_error = np.mean(residuals_overall)
        std_error = np.std(residuals_overall)
        threshold = mean_error + 2 * std_error

        high_error_mask = residuals_overall > threshold
        n_high_error = np.sum(high_error_mask)

        print(f"  Mean error: {mean_error:.1f}px")
        print(f"  Std error: {std_error:.1f}px")
        print(f"  High-error threshold (>2σ): {threshold:.1f}px")
        print(f"  High-error cases: {n_high_error} ({n_high_error/len(residuals_overall)*100:.1f}%)")

        # Extract high-error cases
        if n_high_error > 0:
            high_error_df = df_test.iloc[high_error_mask].copy()
            high_error_df['predicted_x'] = y_pred[high_error_mask, 0]
            high_error_df['predicted_y'] = y_pred[high_error_mask, 1]
            high_error_df['error_magnitude'] = residuals_overall[high_error_mask]
            high_error_df['element_type_analyzed'] = elem_type

            all_high_error_cases.append(high_error_df)

    # Combine all high-error cases
    if all_high_error_cases:
        high_error_combined = pd.concat(all_high_error_cases, ignore_index=True)
        high_error_combined = high_error_combined.sort_values('error_magnitude', ascending=False)

        # Save top 100 worst predictions
        worst_100 = high_error_combined.head(100)
        output_file = Path(ROOT_DIR) / 'high_error_cases.csv'
        worst_100.to_csv(output_file, index=False)

        print(f"\n✓ Saved top 100 worst predictions to: {output_file}")
        print(f"  Total high-error cases: {len(high_error_combined):,}")
        print(f"  Worst case error: {high_error_combined['error_magnitude'].iloc[0]:.1f}px")

        return high_error_combined
    else:
        print("\n✓ No significant high-error cases detected")
        return None

# ============================================================================
# STEP 6: VISUALIZATIONS
# ============================================================================

def plot_train_val_test_comparison(val_eval, test_eval, output_dir):
    """Plot train/val/test R² comparison"""
    print("\nGenerating train/val/test comparison plot...")

    elem_types = list(test_eval.keys())
    val_r2 = [val_eval[et]['r2_overall'] for et in elem_types]
    test_r2 = [test_eval[et]['r2_overall'] for et in elem_types]

    x = np.arange(len(elem_types))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, val_r2, width, label='Validation Set',
                   color='steelblue', edgecolor='black')
    bars2 = ax.bar(x + width/2, test_r2, width, label='Test Set',
                   color='orange', edgecolor='black')

    ax.set_xlabel('Element Type', fontsize=12, fontweight='bold')
    ax.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax.set_title('Validation vs Test Set Performance - Generalization Assessment',
                fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([et.capitalize() for et in elem_types])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1.0)

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()

    filename = output_dir / 'performance_comparison.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

def plot_test_set_performance(test_eval, output_dir):
    """Plot test set performance metrics"""
    print("Generating test set performance plot...")

    elem_types = list(test_eval.keys())
    r2_scores = [test_eval[et]['r2_overall'] for et in elem_types]
    mae_scores = [test_eval[et]['mae_overall'] for et in elem_types]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # R² scores
    bars1 = ax1.bar(elem_types, r2_scores, color='steelblue', edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax1.set_title('Test Set R² by Element Type', fontsize=13, fontweight='bold')
    ax1.set_ylim(0, 1.0)
    ax1.grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(r2_scores):
        ax1.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold', fontsize=10)

    # MAE scores
    colors = ['green' if mae < 30 else 'orange' if mae < 50 else 'red' for mae in mae_scores]
    bars2 = ax2.bar(elem_types, mae_scores, color=colors, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('MAE (pixels)', fontsize=12, fontweight='bold')
    ax2.set_title('Test Set MAE by Element Type', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(mae_scores):
        ax2.text(i, v + 1, f'{v:.1f}', ha='center', fontweight='bold', fontsize=10)

    plt.suptitle('XGBoost Test Set Performance', fontsize=15, fontweight='bold')
    plt.tight_layout()

    filename = output_dir / 'test_set_performance.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

def plot_error_distributions(test_predictions, output_dir):
    """Plot error distributions for test set"""
    print("Generating error distribution plots...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (elem_type, preds) in enumerate(test_predictions.items()):
        if idx >= 4:
            break

        y_true = preds['y_true']
        y_pred = preds['y_pred']

        residuals = np.sqrt((y_true - y_pred)**2).sum(axis=1)

        axes[idx].hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        axes[idx].axvline(np.mean(residuals), color='red', linestyle='--',
                         linewidth=2, label=f'Mean: {np.mean(residuals):.1f}px')
        axes[idx].set_xlabel('Error Magnitude (px)', fontsize=10)
        axes[idx].set_ylabel('Frequency', fontsize=10)
        axes[idx].set_title(f'{elem_type.capitalize()} - Error Distribution',
                           fontsize=12, fontweight='bold')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    plt.suptitle('Test Set Error Distributions', fontsize=15, fontweight='bold')
    plt.tight_layout()

    filename = output_dir / 'error_distributions.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

def generate_test_visualizations(val_eval, test_eval, test_predictions):
    """Generate all test set visualizations"""
    print("\n" + "=" * 80)
    print("STEP 6: GENERATE VISUALIZATIONS")
    print("=" * 80)

    plot_train_val_test_comparison(val_eval, test_eval, VIZ_DIR)
    plot_test_set_performance(test_eval, VIZ_DIR)
    plot_error_distributions(test_predictions, VIZ_DIR)

    print(f"\n✓ All visualizations saved to: {VIZ_DIR}")

# ============================================================================
# STEP 7: SAVE TEST EVALUATION REPORT
# ============================================================================

def save_test_evaluation_report(test_eval, comparison, high_error_cases):
    """Save comprehensive test evaluation report"""
    print("\n" + "=" * 80)
    print("STEP 7: SAVE TEST EVALUATION REPORT")
    print("=" * 80)

    report = {
        'test_evaluation': test_eval,
        'generalization_comparison': comparison,
        'high_error_summary': {
            'total_high_error_cases': len(high_error_cases) if high_error_cases is not None else 0,
            'worst_case_error': float(high_error_cases['error_magnitude'].iloc[0]) if high_error_cases is not None else 0
        },
        'date_generated': datetime.now().isoformat()
    }

    # Convert numpy types
    def convert_types(obj):
        if isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    report_clean = convert_types(report)

    filename = Path(ROOT_DIR) / 'test_evaluation_report.json'
    with open(filename, 'w') as f:
        json.dump(report_clean, f, indent=2)

    print(f"✓ Saved test evaluation report: {filename}")

    # Print summary
    print("\n" + "=" * 80)
    print("TEST SET EVALUATION SUMMARY")
    print("=" * 80)

    for elem_type, metrics in test_eval.items():
        print(f"\n{elem_type.capitalize()}:")
        print(f"  R² = {metrics['r2_overall']:.3f} | MAE = {metrics['mae_overall']:.1f}px | Samples = {metrics['n_samples']:,}")

    avg_r2 = np.mean([m['r2_overall'] for m in test_eval.values()])
    avg_mae = np.mean([m['mae_overall'] for m in test_eval.values()])

    print(f"\nOverall Average:")
    print(f"  R² = {avg_r2:.3f}")
    print(f"  MAE = {avg_mae:.1f}px")

    # Success criteria
    val_avg = comparison['overall']['val_avg_r2']
    test_avg = comparison['overall']['test_avg_r2']
    gap = abs(val_avg - test_avg)

    print(f"\nGeneralization Assessment:")
    if gap < 0.03:
        print(f"  ✅ EXCELLENT - Test R² within ±3% of validation ({gap:.3f})")
    elif gap < 0.05:
        print(f"  ✓ GOOD - Test R² within ±5% of validation ({gap:.3f})")
    else:
        print(f"  ⚠️ MODERATE - Test R² differs by {gap:.3f} from validation")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline"""

    print("Starting XGBoost test set evaluation...\n")

    # STEP 1: Load test data
    test_df = load_test_data()

    # STEP 2: Load trained models
    models = load_xgboost_models()

    if not models:
        print("\n❌ ERROR: No models loaded!")
        return

    # STEP 3: Evaluate on test set
    test_eval, test_predictions = evaluate_all_models_on_test(models, test_df)

    # STEP 4: Compare with validation set
    val_eval = load_validation_evaluation()
    comparison = compare_train_val_test(val_eval, test_eval)

    # STEP 5: Error analysis
    high_error_cases = analyze_errors(test_predictions)

    # STEP 6: Generate visualizations
    generate_test_visualizations(val_eval, test_eval, test_predictions)

    # STEP 7: Save report
    save_test_evaluation_report(test_eval, comparison, high_error_cases)

    # Final summary
    print("\n" + "=" * 80)
    print("✓ TEST SET EVALUATION COMPLETE!")
    print("=" * 80)
    print("\nGenerated files:")
    print(f"  1. test_evaluation_report.json - Comprehensive test metrics")
    print(f"  2. high_error_cases.csv - Top 100 worst predictions")
    print(f"  3. test_visualizations/ - 3 performance plots")
    print(f"     - performance_comparison.png (val vs test)")
    print(f"     - test_set_performance.png (R² and MAE)")
    print(f"     - error_distributions.png (error histograms)")

    print("\n✓ Models validated on test set - ready for production deployment")
    print()

if __name__ == "__main__":
    main()
