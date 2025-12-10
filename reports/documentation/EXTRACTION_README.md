# Template Data Extraction Guide

## Overview

This extraction script processes HTML5 banner templates to extract bounding box coordinates, typography settings, and metadata for ML-based template adaptation.

## Setup

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify File Structure

Ensure your templates are organized as:
```
Ready to Go/
├── Set 1/
│   ├── Animated/
│   │   └── Template_Name_1280x720/
│   │       ├── index.html
│   │       └── css/
│   │           └── style.css
│   └── Static/
└── Set 2/
    ...
```

## Usage

### Option 1: Test on 50 Sample Templates

```bash
python extract_template_data.py
# Choose option "1" when prompted
```

This will:
- Extract 50 random templates
- Generate test output files
- Allow you to verify extraction quality before full run

### Option 2: Full Extraction (All 6,165 Templates)

```bash
python extract_template_data.py
# Choose option "2" when prompted
```

**Expected Runtime**: 15-30 minutes for full extraction

## Output Files

After extraction, you'll find:

1. **training_data.csv** (~60,000-80,000 rows)
   - Flattened dataset for ML training
   - One row per element per template size pair
   - Includes features (source coordinates) and labels (target coordinates)

2. **templates_full.json** (~6,000 templates)
   - Complete template data with all metadata
   - Hierarchical structure preserving element relationships
   - Use for detailed analysis or debugging

3. **extraction_errors.json** (if any issues found)
   - Log of templates with warnings or errors
   - Categorized by severity (error vs warning)
   - Review to identify any problematic templates

## Data Schema

### training_data.csv Columns

| Column | Type | Description |
|--------|------|-------------|
| `template_id` | string | Unique template identifier |
| `theme_name` | string | Template theme/family name |
| `template_type` | string | PictureLed, TextOnly, OfferLed, or TextLed |
| `source_width` | int | Source container width (px) |
| `source_height` | int | Source container height (px) |
| `target_width` | int | Target container width (px) |
| `target_height` | int | Target container height (px) |
| `element_id` | string | Element identifier (logo, mainHeading, etc.) |
| `source_x` | float | Source X coordinate (px) |
| `source_y` | float | Source Y coordinate (px) |
| `target_x` | float | Target X coordinate (px) - LABEL |
| `target_y` | float | Target Y coordinate (px) - LABEL |
| `rel_x` | float | Relative X position (0-1) |
| `rel_y` | float | Relative Y position (0-1) |
| `scale_x` | float | Width scale factor (target/source) |
| `scale_y` | float | Height scale factor (target/source) |

## Validation & Quality Checks

The script automatically validates:

- ✅ Container dimensions are positive
- ✅ Mandatory elements are present (logo, mainHeading, cta_button)
- ✅ Bounding boxes are within container bounds
- ✅ Font sizes are reasonable (10px - 120px)
- ⚠️ Unusual aspect ratios (<0.1 or >10)

## Troubleshooting

### Issue: ImportError for cssutils

**Solution:**
```bash
pip install cssutils --upgrade
```

### Issue: Encoding errors when reading HTML

**Solution:** Script handles UTF-8 encoding automatically. If issues persist, check that template files aren't corrupted.

### Issue: "Container dimensions not found"

**Cause:** Template CSS doesn't follow standard `.container` class pattern

**Solution:** Review the specific template in `extraction_errors.json` and manually verify CSS structure

### Issue: Low extraction success rate (<90%)

**Action:**
1. Review `extraction_errors.json` for common error patterns
2. Check if specific Sets or themes are problematic
3. Verify file permissions (script needs read access to all files)

## Next Steps

After successful extraction:

1. **Exploratory Data Analysis (EDA)**
   - Load `training_data.csv` in Jupyter notebook
   - Analyze coordinate distributions
   - Identify correlations between features
   - Visualize scaling patterns

2. **Data Cleaning** (if needed)
   - Remove outliers (elements >3σ from mean)
   - Handle missing values
   - Filter out templates with validation errors

3. **Model Training** (Phase 1, Week 2)
   - Split data: 70% train, 15% val, 15% test
   - Train baseline linear regression models
   - Evaluate accuracy metrics

## Statistics & Benchmarks

**Expected Results** (full extraction):

- Total templates: ~6,165
- Successful extractions: >5,800 (>94%)
- Training examples: 60,000-80,000
- Extraction time: 15-30 minutes
- Output file sizes:
  - `training_data.csv`: 15-25 MB
  - `templates_full.json`: 80-120 MB

## Support

For issues or questions about the extraction process:

1. Check `extraction_errors.json` for specific error messages
2. Review this README for troubleshooting steps
3. Refer to the main Feasibility Assessment document for technical details

---

**Version**: 1.0
**Last Updated**: 2025-11-26
**Author**: AI/ML Consultant Team
