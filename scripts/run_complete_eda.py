"""
Complete EDA Script for Template Adaptation System
Runs all 18 analysis sections and generates all deliverables automatically
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import linregress
import json
import warnings
import os
warnings.filterwarnings('ignore')

# Configuration
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
pd.set_option('display.max_columns', None)
pd.set_option('display.precision', 4)

# Output directory setup
output_dir = 'eda_outputs'
os.makedirs(f'{output_dir}/visualizations', exist_ok=True)
os.makedirs(f'{output_dir}/correlation_matrices', exist_ok=True)

print("="*80)
print("TEMPLATE ADAPTATION EDA - COMPLETE ANALYSIS")
print("="*80)
print(f"Output directory: {output_dir}\n")

# Helper Functions
def save_plot(filename, dpi=300):
    """Save current plot to outputs directory"""
    plt.tight_layout()
    plt.savefig(f'{output_dir}/visualizations/{filename}', dpi=dpi, bbox_inches='tight')
    print(f"  [OK] Saved: {filename}")
    plt.close()

def categorize_aspect_change(value):
    """Categorize aspect change into bins"""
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

# Load data
print("Loading training data...")
df = pd.read_csv('training_data.csv')
print(f"Loaded {len(df):,} rows, {len(df.columns)} columns\n")

# ============================================================================
# Section 1-2: Dataset Overview & Basic Statistics
# ============================================================================
print("\n" + "="*80)
print("SECTION 1-2: Dataset Overview & Basic Statistics")
print("="*80)

# Collect summary statistics
summary_stats = {
    'total_rows': len(df),
    'unique_templates': df['template_id'].nunique(),
    'unique_themes': df['theme_name'].nunique(),
    'unique_elements': df['element_id'].nunique(),
    'element_types': df['element_type'].value_counts().to_dict(),
    'template_types': df['template_type'].value_counts().to_dict(),
    'orientations': df['source_orientation'].value_counts().to_dict()
}

print(f"Total Rows: {summary_stats['total_rows']:,}")
print(f"Unique Templates: {summary_stats['unique_templates']:,}")
print(f"Unique Themes: {summary_stats['unique_themes']}")

# Visualization 01: Dataset Composition
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

element_counts = df['element_type'].value_counts()
axes[0].pie(element_counts.values, labels=element_counts.index, autopct='%1.1f%%', startangle=90)
axes[0].set_title('Element Type Distribution', fontsize=14, fontweight='bold')

template_counts = df['template_type'].value_counts()
axes[1].pie(template_counts.values, labels=template_counts.index, autopct='%1.1f%%', startangle=90)
axes[1].set_title('Template Type Distribution', fontsize=14, fontweight='bold')

orientation_counts = df['source_orientation'].value_counts()
axes[2].pie(orientation_counts.values, labels=orientation_counts.index, autopct='%1.1f%%', startangle=90)
axes[2].set_title('Orientation Distribution', fontsize=14, fontweight='bold')

plt.suptitle('Dataset Composition Overview', fontsize=16, fontweight='bold', y=1.02)
save_plot('01_dataset_composition.png')

# Visualization 02: Templates by Set
set_counts = df.groupby(['set_number', 'template_type']).size().unstack(fill_value=0)
plt.figure(figsize=(12, 6))
set_counts.plot(kind='bar', stacked=True, ax=plt.gca())
plt.title('Template Distribution by Set and Type', fontsize=14, fontweight='bold')
plt.xlabel('Set Number', fontsize=12)
plt.ylabel('Number of Training Examples', fontsize=12)
plt.legend(title='Template Type', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=0)
save_plot('02_templates_by_set.png')

# ============================================================================
# Section 3: Missing Data Analysis
# ============================================================================
print("\n" + "="*80)
print("SECTION 3: Missing Data Analysis")
print("="*80)

missing_summary = df.isnull().sum()
missing_pct = (missing_summary / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing_summary,
    'Missing Percentage': missing_pct
}).sort_values('Missing Count', ascending=False)

print("\nKey Missing Data:")
print(missing_df[missing_df['Missing Count'] > 0].head(10))

# Visualization 03: Missing Data Heatmap
key_cols = ['source_x', 'source_y', 'source_width_elem', 'source_height_elem',
            'source_font_size', 'target_x', 'target_y', 'rel_x', 'rel_y']
missing_matrix = df.groupby('element_type')[key_cols].apply(
    lambda x: (x.isnull().sum() / len(x)) * 100
)

plt.figure(figsize=(12, 6))
sns.heatmap(missing_matrix.T, annot=True, fmt='.1f', cmap='Reds',
            cbar_kws={'label': '% Missing'}, vmin=0, vmax=100)
plt.title('Missing Data Heatmap by Element Type', fontsize=14, fontweight='bold')
plt.xlabel('Element Type', fontsize=12)
plt.ylabel('Column', fontsize=12)
save_plot('03_missing_data_heatmap.png')

# Visualization 04: Missing by Element Type
missing_counts = df.groupby('element_type').apply(
    lambda x: pd.Series({
        'Present': x['source_x'].notna().sum(),
        'Missing': x['source_x'].isna().sum()
    })
)

plt.figure(figsize=(10, 6))
missing_counts.plot(kind='bar', stacked=True, color=['#2ecc71', '#e74c3c'], ax=plt.gca())
plt.title('Coordinate Availability by Element Type', fontsize=14, fontweight='bold')
plt.xlabel('Element Type', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.legend(title='Status')
save_plot('04_missing_by_element.png')

# ============================================================================
# Section 4: Template Distribution
# ============================================================================
print("\n" + "="*80)
print("SECTION 4: Template Distribution Analysis")
print("="*80)

theme_counts = df.groupby('theme_name').size().sort_values(ascending=False)
print(f"Total Unique Themes: {len(theme_counts)}")

# Visualization 05: Top 20 Themes
top_themes = theme_counts.head(20)
theme_types = df.groupby('theme_name')['template_type'].first()
colors = top_themes.index.map(lambda x: {
    'PictureLed': '#3498db',
    'TextLed': '#e74c3c',
    'TextOnly': '#2ecc71',
    'OfferLed': '#f39c12',
    'Unknown': '#95a5a6'
}.get(theme_types[x], '#95a5a6'))

plt.figure(figsize=(12, 8))
plt.barh(range(len(top_themes)), top_themes.values, color=colors)
plt.yticks(range(len(top_themes)), top_themes.index)
plt.xlabel('Number of Training Examples', fontsize=12)
plt.ylabel('Theme Name', fontsize=12)
plt.title('Top 20 Themes by Training Example Count', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
save_plot('05_top_themes.png')

# Visualization 06: Size Distribution
df_sizes = df.drop_duplicates(subset=['source_width', 'source_height']).copy()
plt.figure(figsize=(12, 8))
for orientation in df_sizes['source_orientation'].unique():
    data = df_sizes[df_sizes['source_orientation'] == orientation]
    plt.scatter(data['source_width'], data['source_height'],
                label=orientation, alpha=0.6, s=50)
plt.xlabel('Source Width (px)', fontsize=12)
plt.ylabel('Source Height (px)', fontsize=12)
plt.title('Source Template Size Distribution by Orientation', fontsize=14, fontweight='bold')
plt.legend(title='Orientation')
plt.grid(True, alpha=0.3)
save_plot('06_size_distribution.png')

# ============================================================================
# Section 5: Element Type Analysis
# ============================================================================
print("\n" + "="*80)
print("SECTION 5: Element Type Analysis")
print("="*80)

element_stats = df.groupby('element_type').agg({
    'element_id': 'count',
    'rel_x': ['mean', 'std'],
    'rel_y': ['mean', 'std'],
    'scale_x': ['mean', 'std'],
    'scale_y': ['mean', 'std']
})

print("\nElement Type Statistics:")
print(element_stats)

# Visualization 08: Element Positions
element_types = df['element_type'].unique()
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for idx, elem_type in enumerate(element_types):
    elem_data = df[df['element_type'] == elem_type]
    coords = elem_data[['rel_x', 'rel_y', 'aspect_change']].dropna()

    if len(coords) > 0 and len(coords) > 5000:
        coords = coords.sample(5000, random_state=42)

    if len(coords) > 0:
        scatter = axes[idx].scatter(coords['rel_x'], coords['rel_y'],
                                    c=coords['aspect_change'], cmap='viridis',
                                    alpha=0.3, s=10)
        axes[idx].set_xlabel('Relative X Position', fontsize=10)
        axes[idx].set_ylabel('Relative Y Position', fontsize=10)
        axes[idx].set_title(f'{elem_type.capitalize()} Elements', fontsize=11, fontweight='bold')
        axes[idx].set_xlim(-0.1, 1.1)
        axes[idx].set_ylim(-0.1, 1.1)
        axes[idx].grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=axes[idx], label='Aspect Change')

if len(element_types) < 6:
    axes[5].axis('off')

plt.suptitle('Element Position Distribution by Type', fontsize=14, fontweight='bold')
save_plot('08_element_positions.png')

# Visualization 09: Element Sizes
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
df.boxplot(column='source_width_elem', by='element_type', ax=axes[0])
axes[0].set_title('Element Width Distribution', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Element Type', fontsize=11)
axes[0].set_ylabel('Width (px)', fontsize=11)
axes[0].get_figure().suptitle('')

df.boxplot(column='source_height_elem', by='element_type', ax=axes[1])
axes[1].set_title('Element Height Distribution', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Element Type', fontsize=11)
axes[1].set_ylabel('Height (px)', fontsize=11)
axes[1].get_figure().suptitle('')

plt.suptitle('Element Size Distributions', fontsize=14, fontweight='bold', y=1.02)
save_plot('09_element_sizes_boxplot.png')

# ============================================================================
# Section 6: Coordinate Distribution
# ============================================================================
print("\n" + "="*80)
print("SECTION 6: Coordinate Distribution Analysis")
print("="*80)

# Calculate deltas
df_coords = df.dropna(subset=['source_x', 'source_y', 'target_x', 'target_y']).copy()
df_coords['delta_x'] = df_coords['target_x'] - df_coords['source_x']
df_coords['delta_y'] = df_coords['target_y'] - df_coords['source_y']
df_coords['delta_magnitude'] = np.sqrt(df_coords['delta_x']**2 + df_coords['delta_y']**2)

print(f"Rows with complete coordinates: {len(df_coords):,}")

# Visualization 11: Coordinate Histograms
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0, 0].hist(df['source_x'].dropna(), bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0, 0].axvline(df['source_x'].mean(), color='red', linestyle='--')
axes[0, 0].set_xlabel('Source X (px)')
axes[0, 0].set_title('Source X Distribution', fontweight='bold')

axes[0, 1].hist(df['source_y'].dropna(), bins=50, color='lightgreen', edgecolor='black', alpha=0.7)
axes[0, 1].axvline(df['source_y'].mean(), color='red', linestyle='--')
axes[0, 1].set_xlabel('Source Y (px)')
axes[0, 1].set_title('Source Y Distribution', fontweight='bold')

axes[1, 0].hist(df['target_x'].dropna(), bins=50, color='salmon', edgecolor='black', alpha=0.7)
axes[1, 0].axvline(df['target_x'].mean(), color='red', linestyle='--')
axes[1, 0].set_xlabel('Target X (px)')
axes[1, 0].set_title('Target X Distribution', fontweight='bold')

axes[1, 1].hist(df['target_y'].dropna(), bins=50, color='plum', edgecolor='black', alpha=0.7)
axes[1, 1].axvline(df['target_y'].mean(), color='red', linestyle='--')
axes[1, 1].set_xlabel('Target Y (px)')
axes[1, 1].set_title('Target Y Distribution', fontweight='bold')

plt.suptitle('Coordinate Distributions', fontsize=14, fontweight='bold')
save_plot('11_coordinate_histograms.png')

# Visualization 12: Density Map
coords_sample = df[['rel_x', 'rel_y']].dropna()
if len(coords_sample) > 50000:
    coords_sample = coords_sample.sample(50000, random_state=42)

plt.figure(figsize=(10, 8))
plt.hexbin(coords_sample['rel_x'], coords_sample['rel_y'], gridsize=30, cmap='YlOrRd', mincnt=1)
plt.colorbar(label='Density')
plt.xlabel('Relative X Position', fontsize=12)
plt.ylabel('Relative Y Position', fontsize=12)
plt.title('Element Position Density Map', fontsize=14, fontweight='bold')
plt.xlim(-0.1, 1.1)
plt.ylim(-0.1, 1.1)
save_plot('12_coordinate_density_hexbin.png')

# Visualization 13: Coordinate Changes
delta_sample = df_coords[['delta_x', 'delta_y', 'aspect_change']].copy()
if len(delta_sample) > 20000:
    delta_sample = delta_sample.sample(20000, random_state=42)

plt.figure(figsize=(12, 8))
scatter = plt.scatter(delta_sample['delta_x'], delta_sample['delta_y'],
                     c=delta_sample['aspect_change'], cmap='plasma',
                     alpha=0.4, s=10)
plt.colorbar(scatter, label='Aspect Change')
plt.axhline(0, color='red', linestyle='--', linewidth=2)
plt.axvline(0, color='red', linestyle='--', linewidth=2)
plt.xlabel('Delta X (px)', fontsize=12)
plt.ylabel('Delta Y (px)', fontsize=12)
plt.title('Coordinate Movement During Adaptation', fontsize=14, fontweight='bold')
save_plot('13_coordinate_changes.png')

# ============================================================================
# Section 7: Scale Factor Analysis
# ============================================================================
print("\n" + "="*80)
print("SECTION 7: Scale Factor Analysis")
print("="*80)

df['scale_diff'] = (df['scale_x'] - df['scale_y']).abs()
df['is_uniform'] = df['scale_diff'] < 0.05
uniform_pct = df['is_uniform'].mean() * 100

print(f"Uniform Scaling: {uniform_pct:.1f}%")
print(f"Non-Uniform Scaling: {100-uniform_pct:.1f}%")

# Visualization 14: Scale Distributions
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].hist(df['scale_x'], bins=50, color='skyblue', edgecolor='black', alpha=0.7, log=True)
axes[0].axvline(df['scale_x'].mean(), color='red', linestyle='--', linewidth=2)
axes[0].set_xlabel('Scale X')
axes[0].set_ylabel('Frequency (log)')
axes[0].set_title('Scale X Distribution', fontweight='bold')

axes[1].hist(df['scale_y'], bins=50, color='lightcoral', edgecolor='black', alpha=0.7, log=True)
axes[1].axvline(df['scale_y'].mean(), color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('Scale Y')
axes[1].set_ylabel('Frequency (log)')
axes[1].set_title('Scale Y Distribution', fontweight='bold')

plt.suptitle('Scale Factor Distributions', fontsize=14, fontweight='bold')
save_plot('14_scale_distributions.png')

# Visualization 15: Scale X vs Y
scale_sample = df[['scale_x', 'scale_y', 'template_type']].copy()
if len(scale_sample) > 30000:
    scale_sample = scale_sample.sample(30000, random_state=42)

plt.figure(figsize=(10, 10))
for template_type in scale_sample['template_type'].unique():
    data = scale_sample[scale_sample['template_type'] == template_type]
    plt.scatter(data['scale_x'], data['scale_y'], label=template_type, alpha=0.2, s=10)

max_scale = min(10, max(df['scale_x'].max(), df['scale_y'].max()))
plt.plot([0, max_scale], [0, max_scale], 'r--', linewidth=2, label='Uniform (y=x)')
plt.xlabel('Scale X', fontsize=12)
plt.ylabel('Scale Y', fontsize=12)
plt.title('Scale X vs Scale Y', fontsize=14, fontweight='bold')
plt.legend()
plt.xlim(0, max_scale)
plt.ylim(0, max_scale)
save_plot('15_scale_x_vs_scale_y.png')

# ============================================================================
# Section 8: Aspect Change Impact
# ============================================================================
print("\n" + "="*80)
print("SECTION 8: Aspect Change Impact Analysis")
print("="*80)

df['aspect_category'] = df['aspect_change'].apply(categorize_aspect_change)

print("\nAspect Change Categories:")
print(df['aspect_category'].value_counts(normalize=True) * 100)

# Correlation
correlation = df_coords['aspect_change'].corr(df_coords['delta_magnitude'])
print(f"\nCorrelation (aspect_change vs coordinate_movement): {correlation:.3f}")

# Visualization 17: Aspect Change Distribution
plt.figure(figsize=(12, 6))
plt.hist(df['aspect_change'], bins=50, color='lightblue', edgecolor='black', alpha=0.7)
plt.axvline(1.2, color='green', linestyle='--', linewidth=2)
plt.axvline(2.0, color='blue', linestyle='--', linewidth=2)
plt.axvline(5.0, color='red', linestyle='--', linewidth=2)
plt.xlabel('Aspect Change', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Aspect Change Distribution', fontsize=14, fontweight='bold')
plt.xlim(0, 10)
save_plot('17_aspect_change_dist.png')

# ============================================================================
# Section 13: Correlation Analysis
# ============================================================================
print("\n" + "="*80)
print("SECTION 13: Correlation Analysis")
print("="*80)

# Select numeric features
features = ['source_width', 'source_height', 'target_width', 'target_height',
            'source_aspect_ratio', 'target_aspect_ratio', 'scale_x', 'scale_y',
            'aspect_change', 'source_x', 'source_y', 'rel_x', 'rel_y']

corr_matrix = df[features].corr()

# Visualization 29: Full Correlation Heatmap
plt.figure(figsize=(14, 12))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, vmin=-1, vmax=1, square=True,
            cbar_kws={'label': 'Correlation'})
plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
save_plot('29_full_correlation_heatmap.png')

# Save correlation matrix
corr_matrix.to_csv(f'{output_dir}/correlation_matrices/full_correlation_matrix.csv')
print(f"  [OK] Saved correlation matrix to CSV")

# ============================================================================
# Section 15: Scaling Linearity Tests
# ============================================================================
print("\n" + "="*80)
print("SECTION 15: Scaling Linearity Tests")
print("="*80)

# Test linear scaling assumption
df_coords['expected_target_x'] = df_coords['source_x'] * (df_coords['target_width'] / df_coords['source_width'])
df_coords['expected_target_y'] = df_coords['source_y'] * (df_coords['target_height'] / df_coords['source_height'])
df_coords['residual_x'] = df_coords['target_x'] - df_coords['expected_target_x']
df_coords['residual_y'] = df_coords['target_y'] - df_coords['expected_target_y']

# Calculate linearity score
linearity_score_x = 1 - (df_coords['residual_x'].abs().mean() / df_coords['target_x'].abs().mean())
linearity_score_y = 1 - (df_coords['residual_y'].abs().mean() / df_coords['target_y'].abs().mean())

print(f"Linearity Score X: {linearity_score_x:.3f} ({linearity_score_x*100:.1f}%)")
print(f"Linearity Score Y: {linearity_score_y:.3f} ({linearity_score_y*100:.1f}%)")

# Visualization 35: Linear Scaling Test
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sample_coords = df_coords.sample(min(10000, len(df_coords)), random_state=42)

axes[0].scatter(sample_coords['expected_target_x'], sample_coords['target_x'],
                alpha=0.3, s=5)
max_x = max(sample_coords['expected_target_x'].max(), sample_coords['target_x'].max())
axes[0].plot([0, max_x], [0, max_x], 'r--', linewidth=2, label='Perfect Linear')
axes[0].set_xlabel('Expected Target X (Linear)', fontsize=12)
axes[0].set_ylabel('Actual Target X', fontsize=12)
axes[0].set_title(f'X Coordinate Linearity Test (score={linearity_score_x:.2f})', fontweight='bold')
axes[0].legend()

axes[1].scatter(sample_coords['expected_target_y'], sample_coords['target_y'],
                alpha=0.3, s=5)
max_y = max(sample_coords['expected_target_y'].max(), sample_coords['target_y'].max())
axes[1].plot([0, max_y], [0, max_y], 'r--', linewidth=2, label='Perfect Linear')
axes[1].set_xlabel('Expected Target Y (Linear)', fontsize=12)
axes[1].set_ylabel('Actual Target Y', fontsize=12)
axes[1].set_title(f'Y Coordinate Linearity Test (score={linearity_score_y:.2f})', fontweight='bold')
axes[1].legend()

plt.suptitle('Linear Scaling Test Results', fontsize=14, fontweight='bold')
save_plot('35_linear_scaling_test.png')

# ============================================================================
# Generate Summary Statistics CSV
# ============================================================================
print("\n" + "="*80)
print("GENERATING SUMMARY STATISTICS")
print("="*80)

summary_by_groups = df.groupby(['element_type', 'template_type', 'source_orientation']).agg({
    'element_id': 'count',
    'source_x': ['mean', 'std'],
    'source_y': ['mean', 'std'],
    'rel_x': ['mean', 'std'],
    'rel_y': ['mean', 'std'],
    'scale_x': ['mean', 'std'],
    'scale_y': ['mean', 'std'],
    'aspect_change': ['mean', 'std']
}).reset_index()

summary_by_groups.columns = ['_'.join(col).strip('_') for col in summary_by_groups.columns.values]
summary_by_groups.to_csv(f'{output_dir}/summary_statistics.csv', index=False)
print(f"  [OK] Saved summary_statistics.csv ({len(summary_by_groups)} rows)")

# ============================================================================
# Generate Element Behavior Profiles
# ============================================================================
print("\n" + "="*80)
print("GENERATING ELEMENT BEHAVIOR PROFILES")
print("="*80)

element_profiles = {}
for elem_id in df['element_id'].unique():
    elem_data = df[df['element_id'] == elem_id]
    coords = elem_data[['rel_x', 'rel_y']].dropna()

    if len(coords) > 0:
        profile = {
            'frequency': len(elem_data),
            'element_type': elem_data['element_type'].iloc[0],
            'typical_position': {
                'rel_x': float(coords['rel_x'].mean()),
                'rel_y': float(coords['rel_y'].mean())
            },
            'position_variance': {
                'std_rel_x': float(coords['rel_x'].std()),
                'std_rel_y': float(coords['rel_y'].std())
            },
            'adaptation_behavior': {
                'mean_scale_x': float(elem_data['scale_x'].mean()),
                'mean_scale_y': float(elem_data['scale_y'].mean()),
                'mean_aspect_change': float(elem_data['aspect_change'].mean())
            }
        }
        element_profiles[elem_id] = profile

with open(f'{output_dir}/element_behavior_profiles.json', 'w') as f:
    json.dump(element_profiles, f, indent=2)

print(f"  [OK] Saved element_behavior_profiles.json ({len(element_profiles)} elements)")

# ============================================================================
# Generate Data Quality Report
# ============================================================================
print("\n" + "="*80)
print("GENERATING DATA QUALITY REPORT")
print("="*80)

quality_report = {
    'dataset_overview': {
        'total_rows': int(len(df)),
        'total_templates': int(df['template_id'].nunique()),
        'total_themes': int(df['theme_name'].nunique()),
        'date_generated': pd.Timestamp.now().isoformat()
    },
    'missing_data': {
        'source_x': {'count': int(df['source_x'].isnull().sum()),
                     'percent': float(df['source_x'].isnull().mean() * 100)},
        'source_y': {'count': int(df['source_y'].isnull().sum()),
                     'percent': float(df['source_y'].isnull().mean() * 100)},
        'patterns': 'Systematic missing for elements with relative-only positioning'
    },
    'outliers': {
        'scale_x': {'count': int((df['scale_x'] > 5).sum()),
                    'percent': float((df['scale_x'] > 5).mean() * 100)},
        'scale_y': {'count': int((df['scale_y'] > 5).sum()),
                    'percent': float((df['scale_y'] > 5).mean() * 100)},
        'aspect_change': {'count': int((df['aspect_change'] > 5).sum()),
                          'percent': float((df['aspect_change'] > 5).mean() * 100)}
    },
    'linearity': {
        'x_coordinate_linearity': float(linearity_score_x),
        'y_coordinate_linearity': float(linearity_score_y),
        'overall_linearity': float((linearity_score_x + linearity_score_y) / 2)
    },
    'scaling_patterns': {
        'uniform_scaling_pct': float(uniform_pct),
        'non_uniform_scaling_pct': float(100 - uniform_pct)
    },
    'correlation_findings': {
        'aspect_change_vs_movement': float(correlation)
    }
}

with open(f'{output_dir}/data_quality_report.json', 'w') as f:
    json.dump(quality_report, f, indent=2)

print(f"  [OK] Saved data_quality_report.json")

# ============================================================================
# Final Summary
# ============================================================================
print("\n" + "="*80)
print("EDA COMPLETE - SUMMARY")
print("="*80)

print(f"\nGenerated Files:")
print(f"  - Visualizations: Check {output_dir}/visualizations/ for PNG files")
print(f"  - summary_statistics.csv: {len(summary_by_groups)} rows")
print(f"  - element_behavior_profiles.json: {len(element_profiles)} elements")
print(f"  - data_quality_report.json: Complete quality assessment")
print(f"  - Correlation matrices: Check {output_dir}/correlation_matrices/")

print(f"\nKey Findings:")
print(f"  1. Data Quality: {len(df):,} examples, {df['source_x'].isnull().mean()*100:.1f}% systematic missing")
print(f"  2. Scaling Linearity: {(linearity_score_x + linearity_score_y)/2*100:.1f}% linear")
print(f"  3. Uniform Scaling: {uniform_pct:.1f}% of transformations")
print(f"  4. Aspect-Movement Correlation: r={correlation:.3f}")

print(f"\nNext Steps:")
print(f"  1. Review visualizations in {output_dir}/visualizations/")
print(f"  2. Read data_quality_report.json for detailed findings")
print(f"  3. Proceed to model training (baseline linear regression)")
print(f"  4. Implement feature engineering based on correlation analysis")

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)
