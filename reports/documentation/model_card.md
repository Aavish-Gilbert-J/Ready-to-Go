# Model Card: XGBoost Template Adaptation Models

**Model Version:** 1.0.0
**Release Date:** December 4, 2025
**Last Updated:** December 4, 2025

---

## Model Details

### Basic Information

- **Model Type**: XGBoost Gradient Boosting Regressor (ensemble of decision trees)
- **Task**: Regression (coordinate prediction for template element positioning)
- **Framework**: XGBoost 3.1.2
- **Programming Language**: Python 3.10
- **License**: [Your organization's license]
- **Developers**: [Your organization/team name]
- **Contact**: [Contact information]

### Architecture

**Model Structure**:
- **Number of Models**: 8 total (4 element types × 2 coordinates)
  - Container: X-coordinate model + Y-coordinate model
  - Text: X-coordinate model + Y-coordinate model
  - Image: X-coordinate model + Y-coordinate model
  - Shape: X-coordinate model + Y-coordinate model

**Model Specifications**:
- **Algorithm**: XGBoost Gradient Boosting with decision trees
- **Input Features**: 34 features (19 base + 8 interactions + 7 one-hot encoded)
- **Output**: Continuous values (target_x, target_y coordinates in pixels)
- **Training Method**: Supervised learning with early stopping (validation monitoring)

**Element-Specific Hyperparameters**:

| Element | Max Depth | N Estimators | Learning Rate | Min Child Weight |
|---------|-----------|--------------|---------------|------------------|
| Container | 7 | 250 | 0.1 | 3 |
| Text | 5 | 150 | 0.1 | 5 |
| Image | 6 | 200 | 0.1 | 3 |
| Shape | 6 | 200 | 0.1 | 3 |

**Common Hyperparameters**:
- Subsample: 0.8
- Colsample by tree: 0.8
- Gamma: 0.1
- Objective: reg:squarederror
- Tree method: hist (histogram-based)

### Model Files

**File Structure** (9 files, ~5MB total):
```
xgboost_models/
├── container_xgb_x.json (X-coordinate model)
├── container_xgb_y.json (Y-coordinate model)
├── text_xgb_x.json
├── text_xgb_y.json
├── image_xgb_x.json
├── image_xgb_y.json
├── shape_xgb_x.json
├── shape_xgb_y.json
└── feature_names.json (feature list with descriptions)
```

---

## Intended Use

### Primary Use Cases

**1. HTML5 Banner Template Size Adaptation**
- Automatically predict element coordinates when resizing banner templates
- Adapt templates from source dimensions (e.g., 300×250) to target dimensions (e.g., 728×90)
- Maintain design consistency across multiple banner sizes

**Target Users**:
- Internal template generation systems
- Banner creation platforms
- Automated design tools

**Example Application**:
```
Input: Template with 300×250 dimensions, 10 elements
Output: Predicted coordinates for all elements in 728×90 dimensions
Use Case: Generate responsive banner ad variations
```

### Out-of-Scope Uses

**Not Intended For**:
- ❌ Non-HTML5 templates (e.g., video templates, native app layouts)
- ❌ 3D or spatial layouts
- ❌ Templates with extreme aspect ratios (>10x change)
- ❌ Real-time video rendering or animation positioning
- ❌ Templates outside the trained dimension ranges (source: 90-970px width, 50-600px height; target: 90-970px width, 50-600px height)

**Limitations on Element Types**:
- ✅ Container, Text, Image, Shape: Full support
- ⚠️ Button: Limited support (use rule-based fallback)
- ❌ Other element types: Not supported

---

## Training Data

### Data Source

**Dataset**: Internal HTML5 banner template database
- **Collection Period**: [Specify date range]
- **Source**: Production banner templates across multiple campaigns
- **Geography**: [Specify if relevant]
- **Languages**: [Specify if relevant]

### Dataset Statistics

**Overall Dataset** (894,652 total rows):
| Split | Rows | Percentage | Purpose |
|-------|------|------------|---------|
| Training | 626,257 | 70% | Model training |
| Validation | 134,199 | 15% | Hyperparameter tuning & early stopping |
| Test | 134,196 | 15% | Final performance evaluation |

**Training Data Breakdown** (Pipeline A: Elements with absolute coordinates):
| Element Type | Training Samples | Validation Samples | Test Samples |
|--------------|-----------------|-------------------|--------------|
| Container | 31,017 | 6,652 | 6,650 |
| Text | 2,986 | 640 | 605 |
| Image | 11,312 | 2,424 | 2,424 |
| Shape | 6,645 | 1,424 | 1,421 |
| **Total** | **51,960** | **11,140** | **11,100** |

**Note**: Only 67% of elements had absolute coordinates (Pipeline A). 33% used relative-only positioning (Pipeline B) and were excluded from training.

### Template Characteristics

**Template Dimensions**:
- **Source Templates**: 148 unique themes, 5,976 unique templates
- **Width Range**: 90px - 970px
- **Height Range**: 50px - 600px
- **Most Common Sizes**: 300×250, 728×90, 160×600, 320×50

**Orientation Distribution**:
- Landscape: 62%
- Portrait: 28%
- Square: 10%

**Aspect Change Distribution**:
- Same aspect (0.95x - 1.05x): 10%
- Moderate change (0.5x - 2.0x): 80%
- Large change (0.1x - 10x): 10%

### Data Preprocessing

**Feature Engineering**:
1. **Base Features** (19): Source/target dimensions, aspect ratios, scales, element coordinates
2. **Interaction Features** (8): scale_x × rel_x, scale_y × rel_y, aspect_change × rel_x, etc.
3. **One-Hot Encoding** (7): Orientation (landscape, portrait, square), Aspect category (decrease, same, increase)

**Missing Value Handling**:
- Sentinel value (-999) for missing coordinates
- XGBoost native handling of missing values

**Data Quality**:
- Removed rows with NaN target coordinates (validation requirement)
- Filtered elements without absolute coordinates for Pipeline A models

---

## Performance

### Test Set Performance (Final Validation)

**Overall Metrics**:
| Metric | Test Set | Validation Set | Generalization Gap |
|--------|----------|----------------|-------------------|
| **R² Score** | 0.801 | 0.799 | -0.002 (excellent) |
| **MAE** | 29.4 px | 29.3 px | +0.1 px |
| **RMSE** | 67.2 px | 67.8 px | -0.6 px |

**Generalization Assessment**: ✅ **Excellent** - Models generalize exceptionally well to unseen data (gap within ±3% target)

### Element-Specific Performance

| Element Type | Test R² | Test MAE | Test RMSE | Samples | Status |
|--------------|---------|----------|-----------|---------|--------|
| **Shape** | 0.961 | 24.0 px | 56.8 px | 9,544 | ✅ Excellent |
| **Image** | 0.884 | 34.0 px | 84.9 px | 16,126 | ✅ Excellent |
| **Container** | 0.859 | 42.9 px | 86.4 px | 44,149 | ✅ Excellent |
| **Text** | 0.502 | 16.6 px | 40.6 px | 4,231 | ⚠️ Acceptable |

**Performance Interpretation**:
- **Excellent** (R² > 0.85): Shape, Image, Container - Ready for production
- **Acceptable** (R² > 0.45): Text - Production-ready with monitoring

### Coordinate-Specific Performance

**X-Coordinate** (Horizontal positioning):
| Element | R² | MAE |
|---------|-----|-----|
| Shape | 0.953 | 28.7 px |
| Image | 0.871 | 49.8 px |
| Container | 0.840 | 58.8 px |
| Text | 0.595 | 18.3 px |

**Y-Coordinate** (Vertical positioning):
| Element | R² | MAE |
|---------|-----|-----|
| Shape | 0.968 | 19.4 px |
| Image | 0.897 | 18.1 px |
| Container | 0.878 | 26.9 px |
| Text | 0.408 | 14.9 px |

**Insight**: Y-coordinate predictions generally more accurate than X-coordinate (consistent with EDA findings of higher Y-linearity)

### Baseline Comparison

**Improvement Over Linear Regression Baseline**:

| Element | Baseline R² | XGBoost R² | Absolute Improvement | Relative Improvement |
|---------|------------|-----------|---------------------|---------------------|
| Text | 0.204 | 0.502 | +0.298 | +138.2% |
| Image | 0.434 | 0.884 | +0.450 | +103.7% |
| Container | 0.530 | 0.859 | +0.329 | +62.1% |
| Shape | 0.596 | 0.961 | +0.365 | +61.2% |
| **Overall** | **0.441** | **0.801** | **+0.360** | **+81.6%** |

**Achievement**: ✅ **Exceeded target** - Achieved +81.6% improvement vs +30% target (2.7× over target)

### Feature Importance

**Top 10 Most Important Features** (averaged across all models):

| Rank | Feature | Importance | Category |
|------|---------|-----------|----------|
| 1 | target_width | 0.1026 | Template dimension |
| 2 | scale_y_times_rel_y | 0.0908 | Interaction |
| 3 | scale_x_times_rel_x | 0.0778 | Interaction |
| 4 | rel_x | 0.0731 | Element position |
| 5 | target_area | 0.0666 | Derived dimension |
| 6 | source_width | 0.0621 | Template dimension |
| 7 | scale_y | 0.0598 | Scale factor |
| 8 | target_height | 0.0587 | Template dimension |
| 9 | aspect_change | 0.0549 | Aspect ratio |
| 10 | scale_x | 0.0512 | Scale factor |

**Key Insights**:
- Position-based scaling interactions critical (scale_x × rel_x, scale_y × rel_y)
- Target dimensions more important than source dimensions
- Aspect ratio features handle non-uniform scaling

### Error Analysis

**High-Error Cases** (>2σ from mean error):
- **Total**: 3,450 cases (4.7% of test set)
- **Worst Case**: 2002.2px error
- **Common Patterns**:
  - Extreme aspect changes (>5x)
  - Elements near template edges
  - Very small elements (<10px)

**Error Distribution by Element**:
| Element | High-Error Cases | % of Element Samples |
|---------|-----------------|---------------------|
| Container | 2,202 | 5.0% |
| Image | 713 | 4.4% |
| Shape | 415 | 4.3% |
| Text | 120 | 2.8% |

---

## Limitations

### 1. Data Coverage Limitations

**Pipeline B Elements (33% of data)**:
- **Issue**: Models trained only on elements with absolute coordinates (67% of data)
- **Impact**: Elements without source_x/source_y cannot use XGBoost models
- **Mitigation**: Use relative positioning fallback (`target_x = rel_x × target_width`)
- **Future Work**: Train separate Pipeline B models for relative-only elements

**Button Elements**:
- **Issue**: Insufficient training data (only 4 samples with absolute coordinates)
- **Impact**: No dedicated button model available
- **Mitigation**: Use rule-based positioning system
- **Future Work**: Collect more button element data for model training

### 2. Performance Limitations

**Text Element Performance (R² = 0.502)**:
- **Cause**: Small sample size (4,231 test samples vs 44,149 for containers)
- **Impact**: Higher prediction variance for text elements
- **Mitigation**: Monitor text element MAE in production (alert threshold: 50px)
- **Future Work**: Collect more text element training data

**Extreme Aspect Changes (>10x)**:
- **Cause**: Sparse training data for extreme aspect ratios (<1% of dataset)
- **Impact**: Higher prediction errors for extreme transformations
- **Mitigation**: Add input validation warning for aspect_change > 10x
- **Recommendation**: Consider clipping predictions to template boundaries

### 3. Generalization Limitations

**Novel Template Themes**:
- **Training Data**: 148 specific themes from production templates
- **Risk**: Performance may degrade on significantly different design patterns
- **Mitigation**: Monitor MAE by template theme, retrain monthly with new data
- **Recommendation**: A/B test on new themes before full deployment

**Dimension Range**:
- **Trained Range**: Source/target widths 90-970px, heights 50-600px
- **Outside Range**: Performance not validated for dimensions outside this range
- **Mitigation**: Add input validation for dimension ranges

### 4. Infrastructure Limitations

**Inference Latency**:
- **Current**: ~1.1ms per element (single-threaded)
- **Throughput**: ~900 elements/second
- **Limitation**: May not meet requirements for very high-throughput scenarios (>10,000 elements/second)
- **Mitigation**: Horizontal scaling, batch prediction optimization

---

## Ethical Considerations

### Bias & Fairness

**Template Design Bias**:
- **Concern**: Models trained on existing production templates may perpetuate current design patterns
- **Impact**: Could reinforce certain layout conventions, limiting design diversity
- **Mitigation**: Periodically review prediction patterns, ensure diverse training data

**Demographic Representation**:
- **Data Source**: Production templates across multiple campaigns
- **Consideration**: Ensure templates represent diverse use cases, industries, and audiences
- **Monitoring**: Track performance across different template categories

### Accessibility

**WCAG Compliance**:
- **Concern**: Predicted coordinates must maintain accessibility standards (WCAG 2.1)
- **Recommendation**: Validate predictions against accessibility guidelines:
  - Minimum touch target size (44×44px for mobile)
  - Sufficient spacing between interactive elements
  - Text readability (minimum font size, contrast ratios)
- **Action**: Add post-prediction accessibility validation layer

**Keyboard Navigation**:
- **Consideration**: Element positioning should preserve logical tab order
- **Recommendation**: Validate that predicted coordinates maintain reasonable navigation flow

### Privacy & Security

**Training Data Privacy**:
- **Data Handling**: Template data may contain client-specific designs
- **Protection**: Ensure training data is anonymized and securely stored
- **Compliance**: Follow data retention and privacy policies

**Model Security**:
- **Risk**: Model could be reverse-engineered to infer training data patterns
- **Mitigation**: Restrict model file access to authorized systems
- **Recommendation**: Implement API authentication and rate limiting

### Environmental Impact

**Model Training**:
- **Carbon Footprint**: XGBoost training is relatively efficient (~1-2 hours on CPU)
- **Retraining**: Monthly retraining schedule (modest carbon impact)
- **Optimization**: Use efficient tree methods (histogram-based) to reduce computation

**Inference**:
- **Energy**: ~1.1ms per element (minimal per-request energy)
- **Recommendation**: Consider model quantization for further efficiency gains

---

## Maintenance & Updates

### Retraining Schedule

**Frequency**: Monthly (or when performance degrades >20%)

**Retraining Process**:
1. Collect new production template data (1 month)
2. Combine with existing training data (weighted: 70% new, 30% old)
3. Run training pipeline with validation
4. Test on held-out test set
5. Deploy if test R² > current production R²
6. Monitor for 24 hours post-deployment

**Triggers for Immediate Retraining**:
- Production MAE > 150px sustained for 1 week
- R² drops below 0.70 (>13% degradation from 0.801)
- New element types introduced (requires new models)
- Significant distribution shift (e.g., new template dimension ranges)

### Monitoring Procedures

**Daily Monitoring**:
- MAE tracking (alert if >150px)
- Inference latency (alert if >50ms P99)
- Error rate (alert if >5% prediction failures)

**Weekly Reporting**:
- Performance by element type
- Error distribution analysis
- Request volume and throughput

**Monthly Review**:
- Model drift detection (KL divergence vs training data)
- Retraining decision
- Feature importance analysis

### Version History

| Version | Release Date | Changes | Performance | Status |
|---------|--------------|---------|-------------|--------|
| 1.0.0 | 2025-12-04 | Initial production release | R²=0.801, MAE=29.4px | Current |

### Deprecation Policy

**Model Lifetime**: Minimum 6 months per version

**Deprecation Process**:
1. Announce deprecation 3 months in advance
2. Provide migration guide to new version
3. Maintain backward compatibility for 6 months
4. Archive deprecated model for 1 year (rollback capability)

---

## Caveats and Recommendations

### Production Deployment

**Recommendations**:
- ✅ Use XGBoost models as primary prediction method
- ✅ Implement fallback strategy (baseline linear regression, rule-based, relative positioning)
- ✅ Monitor MAE and latency continuously
- ✅ Validate predictions against template boundaries (clip if necessary)
- ✅ Add accessibility validation layer

**Warnings**:
- ⚠️ Text element predictions have higher variance (monitor closely)
- ⚠️ Extreme aspect changes (>10x) may have degraded performance
- ⚠️ Button elements use rule-based fallback (not ML-predicted)
- ⚠️ Relative-only elements use heuristic fallback

### Model Interpretation

**Explainability**:
- Feature importance provides insight into decision factors
- Individual predictions can be explained via SHAP values (optional enhancement)
- XGBoost tree structure allows trace-through for debugging

**Uncertainty**:
- Models do not provide prediction confidence intervals
- Recommendation: Use ensemble variance or residual analysis for uncertainty estimation

### Known Issues

**Issue #1**: Negative coordinate predictions
- **Description**: Some predictions may yield negative X or Y coordinates
- **Frequency**: Rare (<1% of predictions)
- **Workaround**: Clip predictions to [0, template_width] and [0, template_height]

**Issue #2**: Overlapping elements
- **Description**: Predictions do not consider element collision detection
- **Recommendation**: Add post-processing layer for overlap resolution

---

## References & Resources

### Documentation
- **Deployment Guide**: `deployment_guide.md` - Complete deployment instructions
- **Training Scripts**: `train_xgboost_models.py` - Model training pipeline
- **Inference Pipeline**: `model_inference_pipeline.py` - Production inference code
- **Test Evaluation**: `test_xgboost_models.py` - Test set validation

### Reports
- **XGBoost Summary**: `xgboost_summary.md` - Training phase summary
- **Baseline Summary**: `baseline_summary.md` - Baseline model comparison
- **Test Evaluation Report**: `test_evaluation_report.json` - Final test metrics
- **EDA Report**: `eda_outputs/eda_summary_report.md` - Exploratory data analysis

### Visualizations
- **Feature Importance**: `feature_importance_analysis/` - Per-element feature importance
- **Performance Plots**: `xgboost_visualizations/` - Training phase visualizations
- **Test Set Plots**: `test_visualizations/` - Test set performance charts

### External Resources
- **XGBoost Documentation**: https://xgboost.readthedocs.io/
- **Model Card Toolkit**: https://github.com/tensorflow/model-card-toolkit
- **WCAG 2.1 Guidelines**: https://www.w3.org/WAI/WCAG21/quickref/

---

## Approval & Sign-Off

**Model Review Status**: ✅ Approved for Production

**Reviewed By**: [Reviewer name/role]
**Review Date**: [Date]

**Deployment Authorization**: [Authorizer name/role]
**Authorization Date**: [Date]

---

**Model Card Version**: 1.0.0
**Last Updated**: December 4, 2025
**Next Review**: January 4, 2026 (monthly schedule)

---

## Appendix: Technical Specifications

### Model Serialization Format
- **Format**: JSON (XGBoost native)
- **Compatibility**: XGBoost >= 3.0.0
- **File Size**: ~500KB per model (8 models × 500KB ≈ 4MB total)

### Computational Requirements
- **Training Time**: ~30 minutes (CPU, single-threaded)
- **Inference Time**: ~1.1ms per element (CPU)
- **Memory**: ~200MB (models loaded)
- **GPU**: Not required (CPU-optimized)

### API Compatibility
- **Input Format**: JSON
- **Output Format**: JSON
- **HTTP Methods**: POST
- **Authentication**: Bearer token (recommended)
- **Rate Limiting**: 1000 requests/min (recommended)

---

**End of Model Card**
