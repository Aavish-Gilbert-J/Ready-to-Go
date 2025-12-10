# Baseline Linear Regression Models - Summary Report

**Date**: 2025-12-03 21:30:05
**Models Trained**: 4
**Dataset**: training_data.csv (894,652 rows)

## Performance Summary

### Overall Results

| Element Type | R² Overall | R² X | R² Y | MAE (px) | RMSE (px) | Samples |
|-------------|-----------|------|------|----------|-----------|---------|
| Shape | 0.596 | 0.653 | 0.539 | 111.3 | 169.7 | 9,493 |
| Container | 0.530 | 0.460 | 0.599 | 101.1 | 158.7 | 44,310 |
| Image | 0.434 | 0.441 | 0.428 | 103.2 | 178.2 | 16,160 |
| Text | 0.204 | 0.205 | 0.204 | 22.8 | 50.7 | 4,266 |


### Key Findings

1. **Best Performing Element**: Shape (R² = 0.596, MAE = 111.3px)
2. **Worst Performing Element**: Text (R² = 0.204, MAE = 22.8px)
3. **Average R²**: 0.441
4. **Average MAE**: 84.6 pixels

### Comparison to EDA Expectations

**Expected (from EDA)**: R² = 0.35-0.45 (based on 43% linearity)
**Actual**: R² = 0.441

**Analysis**: ✓ Performance meets expectations

### Elements Requiring Advanced Models (R² < 0.50)

Priority targets for XGBoost implementation (Week 2, Days 3-4):

- **Image**: R² = 0.434, MAE = 103.2px (potential improvement: +20-30% R²)
- **Text**: R² = 0.204, MAE = 22.8px (potential improvement: +20-30% R²)


## Performance by Coordinate

### X Coordinate Performance
- Shape: R² = 0.653, MAE = 134.1px
- Container: R² = 0.460, MAE = 134.1px
- Image: R² = 0.441, MAE = 152.2px
- Text: R² = 0.205, MAE = 25.1px


### Y Coordinate Performance
- Shape: R² = 0.539, MAE = 88.5px
- Container: R² = 0.599, MAE = 68.1px
- Image: R² = 0.428, MAE = 54.2px
- Text: R² = 0.204, MAE = 20.6px



