# Template Adaptation Model - Deployment Guide

**Version:** 1.0.0
**Date:** December 4, 2025
**Status:** Production-Ready

---

## Overview

This deployment guide provides comprehensive instructions for deploying XGBoost models for HTML5 banner template size adaptation to production environments.

### Model Performance Summary

| Metric | Validation | Test | Status |
|--------|-----------|------|--------|
| **Overall R²** | 0.799 | 0.801 | ✅ Excellent |
| **Overall MAE** | 29.3px | 29.4px | ✅ Excellent |
| **Generalization Gap** | - | 0.002 | ✅ Excellent |

**Improvement over Baseline**: +81.2% (exceeded +30% target by 2.7x)

### Element-Specific Performance

| Element | Test R² | Test MAE | Status |
|---------|---------|----------|--------|
| Shape | 0.961 | 24.0px | ✅ Production-ready |
| Image | 0.884 | 34.0px | ✅ Production-ready |
| Container | 0.859 | 42.9px | ✅ Production-ready |
| Text | 0.502 | 16.6px | ⚠️ Acceptable with monitoring |

---

## System Requirements

### Hardware Requirements
- **CPU**: 2+ cores (4+ recommended for high throughput)
- **RAM**: 2GB minimum (4GB recommended)
- **Storage**: 100MB for models + dependencies
- **Network**: Standard network connectivity

### Software Requirements
- **Python**: 3.8 or higher (3.10 recommended)
- **Operating System**: Windows, Linux, or macOS
- **Dependencies**:
  - xgboost >= 3.1.0
  - numpy >= 1.20.0
  - pandas >= 1.3.0
  - scikit-learn >= 1.0.0 (for metrics only)

### Performance Specifications
- **Inference Latency**: ~1.1ms per element (target: <50ms)
- **Throughput**: ~900 elements/second (single-threaded)
- **Model Loading Time**: ~1.5 seconds (one-time at startup)
- **Memory Footprint**: ~200MB (with models loaded)

---

## Installation

### Step 1: Install Python Dependencies

Create and activate a virtual environment (recommended):

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

Install required packages:

```bash
pip install -r production_requirements.txt
```

**production_requirements.txt**:
```
xgboost>=3.1.0
numpy>=1.20.0
pandas>=1.3.0
scikit-learn>=1.0.0
```

### Step 2: Download Model Files

Ensure the following files are present in the `xgboost_models/` directory:

```
xgboost_models/
├── container_xgb_x.json
├── container_xgb_y.json
├── text_xgb_x.json
├── text_xgb_y.json
├── image_xgb_x.json
├── image_xgb_y.json
├── shape_xgb_x.json
├── shape_xgb_y.json
└── feature_names.json
```

**Total Size**: ~5MB

### Step 3: Verify Installation

Test the inference pipeline:

```bash
python model_inference_pipeline.py
```

Expected output:
```
✓ Inference pipeline ready with 4 element types
Inference time: ~3-5ms for 3 elements
```

---

## Model Loading

### Python API

```python
from model_inference_pipeline import TemplateAdaptationInference

# Initialize pipeline (one-time at application startup)
inference = TemplateAdaptationInference(models_dir='xgboost_models/')

# Define templates
source_template = {
    'width': 300,
    'height': 250,
    'orientation': 'landscape'
}

target_template = {
    'width': 728,
    'height': 90,
    'orientation': 'landscape'
}

# Define elements
elements = [
    {
        'element_id': 'logo',
        'element_type': 'image',
        'source_x': 10,
        'source_y': 10,
        'rel_x': 0.033,
        'rel_y': 0.04,
        'source_width_elem': 50,
        'source_height_elem': 50
    },
    # ... more elements
]

# Predict coordinates
predictions = inference.predict(source_template, target_template, elements, log_performance=True)

# Access results
for pred in predictions:
    print(f"{pred['element_id']}: x={pred['target_x']:.1f}, y={pred['target_y']:.1f}")
```

---

## API Endpoint Design

### REST API Specification

**Endpoint**: `POST /api/v1/adapt-template`

**Request Headers**:
```
Content-Type: application/json
Authorization: Bearer <API_KEY>  # if authentication enabled
```

**Request Body**:
```json
{
  "source_template": {
    "width": 300,
    "height": 250,
    "orientation": "landscape"
  },
  "target_template": {
    "width": 728,
    "height": 90,
    "orientation": "landscape"
  },
  "elements": [
    {
      "element_id": "logo",
      "element_type": "image",
      "source_x": 10,
      "source_y": 10,
      "rel_x": 0.033,
      "rel_y": 0.04,
      "source_width_elem": 50,
      "source_height_elem": 50
    },
    {
      "element_id": "headline",
      "element_type": "text",
      "source_x": 150,
      "source_y": 100,
      "rel_x": 0.5,
      "rel_y": 0.4,
      "source_width_elem": 200,
      "source_height_elem": 30
    }
  ]
}
```

**Response (Success - 200 OK)**:
```json
{
  "status": "success",
  "predictions": [
    {
      "element_id": "logo",
      "element_type": "image",
      "target_x": 51.2,
      "target_y": -14.1
    },
    {
      "element_id": "headline",
      "element_type": "text",
      "target_x": 195.8,
      "target_y": 15.6
    }
  ],
  "metadata": {
    "model_version": "1.0.0",
    "inference_time_ms": 2.3,
    "timestamp": "2025-12-04T09:12:24Z"
  }
}
```

**Response (Error - 400 Bad Request)**:
```json
{
  "status": "error",
  "error_code": "INVALID_INPUT",
  "message": "Missing required key 'width' in source_template",
  "timestamp": "2025-12-04T09:12:24Z"
}
```

### Flask Example Implementation

```python
from flask import Flask, request, jsonify
from model_inference_pipeline import TemplateAdaptationInference
from datetime import datetime

app = Flask(__name__)
inference = TemplateAdaptationInference(models_dir='xgboost_models/')

@app.route('/api/v1/adapt-template', methods=['POST'])
def adapt_template():
    try:
        data = request.get_json()

        # Extract inputs
        source_template = data['source_template']
        target_template = data['target_template']
        elements = data['elements']

        # Predict
        start_time = datetime.now()
        predictions = inference.predict(source_template, target_template, elements)
        inference_time_ms = (datetime.now() - start_time).total_seconds() * 1000

        return jsonify({
            'status': 'success',
            'predictions': predictions,
            'metadata': {
                'model_version': '1.0.0',
                'inference_time_ms': round(inference_time_ms, 2),
                'timestamp': datetime.now().isoformat()
            }
        }), 200

    except KeyError as e:
        return jsonify({
            'status': 'error',
            'error_code': 'INVALID_INPUT',
            'message': f'Missing required field: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 400

    except Exception as e:
        app.logger.error(f"Prediction error: {e}")
        return jsonify({
            'status': 'error',
            'error_code': 'INTERNAL_ERROR',
            'message': 'An error occurred during prediction',
            'timestamp': datetime.now().isoformat()
        }), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

---

## Monitoring & Alerting

### Key Metrics to Monitor

#### 1. Prediction Performance
- **MAE (Mean Absolute Error)**: Track daily/weekly MAE in production
  - **Target**: <50px average
  - **Alert Threshold**: >150px sustained for 1 hour
  - **Action**: Investigate input data distribution shift

#### 2. Inference Latency
- **P50 Latency**: Median inference time per element
  - **Target**: <10ms
  - **Alert Threshold**: >50ms for 5 minutes
  - **Action**: Check CPU/memory resources, consider scaling

- **P99 Latency**: 99th percentile latency
  - **Target**: <50ms
  - **Alert Threshold**: >200ms
  - **Action**: Investigate outlier cases

#### 3. Error Rates
- **Prediction Errors**: Failed predictions due to invalid input
  - **Target**: <1% of requests
  - **Alert Threshold**: >5% for 10 minutes
  - **Action**: Review input validation and client-side data quality

#### 4. Model Drift
- **Distribution Drift**: Monitor source/target dimension distributions
  - **Metric**: KL divergence vs training data
  - **Alert Threshold**: KL divergence > 0.5
  - **Action**: Consider model retraining

### Logging Setup

**Recommended Log Format**:
```json
{
  "timestamp": "2025-12-04T09:12:24.123Z",
  "request_id": "req_abc123",
  "source_dimensions": "300x250",
  "target_dimensions": "728x90",
  "n_elements": 5,
  "inference_time_ms": 4.2,
  "mae_predicted": 32.5,
  "status": "success"
}
```

**What to Log**:
- ✅ Request metadata (timestamp, request_id, dimensions)
- ✅ Inference performance (latency, n_elements)
- ✅ Predictions with high error (MAE > 100px)
- ✅ Input validation failures
- ❌ Don't log: Full element coordinates (PII/privacy concern if user data)

### Dashboard Metrics

Create a monitoring dashboard with:
1. **MAE Over Time** (line chart, daily aggregation)
2. **Latency Distribution** (histogram, hourly)
3. **Request Volume** (line chart, hourly)
4. **Error Rate** (line chart, hourly)
5. **Element Type Distribution** (pie chart, weekly)

---

## Maintenance Procedures

### Model Retraining

**Frequency**: Monthly (or when performance degrades >20%)

**Process**:
1. Collect new template adaptation data (1 month of production logs)
2. Combine with existing training data (weighted: 70% new, 30% old)
3. Run complete training pipeline:
   ```bash
   python train_xgboost_models.py
   python test_xgboost_models.py
   ```
4. Validate performance on held-out test set
5. If test R² > current production R², deploy new models
6. Monitor for 24 hours post-deployment

### Model Versioning

**Directory Structure**:
```
models/
├── v1.0.0/  (current production)
│   ├── xgboost_models/
│   └── metadata.json
├── v1.1.0/  (candidate for deployment)
│   ├── xgboost_models/
│   └── metadata.json
└── v0.9.0/  (previous production - rollback)
    ├── xgboost_models/
    └── metadata.json
```

**Metadata File** (`metadata.json`):
```json
{
  "version": "1.0.0",
  "training_date": "2025-12-03",
  "test_r2": 0.801,
  "test_mae": 29.4,
  "n_training_samples": 626257,
  "model_type": "xgboost",
  "deployment_date": "2025-12-04",
  "status": "production"
}
```

### Performance Degradation Response

**If Production MAE > 150px sustained**:
1. Check for data quality issues (malformed inputs)
2. Analyze error distribution by template dimensions
3. Verify no distribution shift in source/target sizes
4. Consider temporary rollback to previous model version
5. Investigate root cause (new template themes, edge cases)
6. Retrain if necessary

### Rollback Procedure

**Steps**:
1. Stop current production API
2. Swap `xgboost_models/` directory to previous version
3. Restart API with previous model version
4. Monitor MAE and latency for 1 hour
5. Document rollback reason and resolution

**Estimated Rollback Time**: <5 minutes

---

## Edge Cases & Limitations

### 1. Relative-Only Positioned Elements (33% of Data)

**Issue**: Models trained only on elements with absolute coordinates (Pipeline A). Elements without `source_x`/`source_y` (Pipeline B) are not covered.

**Affected Elements**:
- Elements using only `rel_x`/`rel_y` positioning
- Approximately 33% of elements in original dataset

**Mitigation**:
- Use fallback heuristic: `target_x = rel_x * target_width`, `target_y = rel_y * target_height`
- Flag in response: `"positioning_method": "relative_fallback"`
- Future enhancement: Train separate Pipeline B models

**Code Example**:
```python
if element.get('source_x') is None or element.get('source_y') is None:
    # Fallback to relative positioning
    target_x = element['rel_x'] * target_template['width']
    target_y = element['rel_y'] * target_template['height']
    return {'target_x': target_x, 'target_y': target_y, 'method': 'relative_fallback'}
```

### 2. Button Elements (Insufficient Training Data)

**Issue**: Button element had only 4 samples with absolute coordinates (99.995% relative-only). No model trained.

**Mitigation**:
- Use rule-based positioning based on button location patterns
- Common patterns:
  - **CTA Buttons**: Typically bottom-right (rel_x=0.7-0.9, rel_y=0.7-0.9)
  - **Nav Buttons**: Typically top-right (rel_x=0.8-1.0, rel_y=0.0-0.2)
- Return `"positioning_method": "rule_based"`

**Code Example**:
```python
if element['element_type'] == 'button':
    # Rule-based positioning for CTA buttons
    if element.get('rel_y', 0) > 0.6:  # Bottom placement
        target_x = target_width * 0.8
        target_y = target_height * 0.8
    else:  # Top placement
        target_x = target_width * 0.85
        target_y = target_height * 0.1
    return {'target_x': target_x, 'target_y': target_y, 'method': 'rule_based'}
```

### 3. Extreme Aspect Ratio Changes (aspect_change > 10x)

**Issue**: Models trained primarily on moderate aspect changes (0.1x - 10x). Extreme changes may have higher errors.

**Distribution**:
- **90%** of training data: aspect_change between 0.5x - 2.0x
- **5%**: aspect_change > 2.0x
- **<1%**: aspect_change > 10x

**Mitigation**:
- Add validation warning if aspect_change > 10x
- Consider capping predicted coordinates to template boundaries
- Monitor performance on extreme cases

**Code Example**:
```python
aspect_change = (target_width/target_height) / (source_width/source_height)
if aspect_change > 10 or aspect_change < 0.1:
    logger.warning(f"Extreme aspect change detected: {aspect_change:.2f}x")
    # Clip predictions to template boundaries
    pred['target_x'] = max(0, min(pred['target_x'], target_width))
    pred['target_y'] = max(0, min(pred['target_y'], target_height))
    pred['warning'] = 'extreme_aspect_change'
```

### 4. Novel Template Themes (Distribution Shift)

**Issue**: Models trained on 148 specific themes. Performance may degrade on significantly different design patterns.

**Mitigation**:
- Monitor MAE by template theme in production
- Collect new theme data for retraining
- Consider ensemble with baseline linear model for robustness

---

## Fallback Strategy

### Decision Tree for Prediction Method

```
├─ Element has source_x/source_y?
│  ├─ YES: Use XGBoost model (primary)
│  │  └─ MAE prediction > 150px?
│  │     ├─ YES: Use baseline linear regression (fallback)
│  │     └─ NO: Return XGBoost prediction
│  └─ NO: Element is relative-only
│     ├─ Element type = button?
│     │  └─ YES: Use rule-based positioning
│     └─ NO: Use relative positioning heuristic
```

### Implementation

```python
def predict_with_fallback(source, target, element, inference, baseline_model):
    """Predict with fallback strategy"""

    # Check for absolute coordinates
    if element.get('source_x') is None or element.get('source_y') is None:
        # Relative-only positioning
        if element['element_type'] == 'button':
            return rule_based_button_positioning(target, element)
        else:
            return relative_positioning_fallback(target, element)

    # Primary: XGBoost prediction
    xgb_pred = inference.predict_single(source, target, element)

    # Estimate confidence (simplified)
    predicted_mae = estimate_mae(element, source, target)

    if predicted_mae > 150:  # Low confidence
        # Fallback: Baseline linear regression
        baseline_pred = baseline_model.predict(source, target, element)
        return {**baseline_pred, 'method': 'baseline_fallback'}

    return {**xgb_pred, 'method': 'xgboost_primary'}
```

---

## Deployment Checklist

### Pre-Deployment

- [ ] All model files present in `xgboost_models/` (9 files)
- [ ] Python dependencies installed (`pip install -r production_requirements.txt`)
- [ ] Inference pipeline tested locally (`python model_inference_pipeline.py`)
- [ ] API endpoint implemented and tested
- [ ] Logging configured (request/response logging)
- [ ] Monitoring dashboard set up (MAE, latency, error rate)
- [ ] Alerting configured (MAE > 150px, latency > 50ms)

### Deployment

- [ ] Deploy to staging environment
- [ ] Run smoke tests (10-100 sample predictions)
- [ ] Verify MAE and latency meet targets
- [ ] Load test (1000 requests/min for 10 minutes)
- [ ] Deploy to production with canary deployment (10% traffic)
- [ ] Monitor for 24 hours
- [ ] Gradually increase to 100% traffic

### Post-Deployment

- [ ] Document deployment date and model version
- [ ] Set up weekly performance reports
- [ ] Schedule monthly retraining review
- [ ] Archive previous model version for rollback

---

## Support & Troubleshooting

### Common Issues

**Issue**: Inference time > 50ms

**Cause**: CPU throttling, insufficient resources, or large batch size

**Solution**:
- Check CPU usage and scale horizontally
- Reduce batch size for concurrent requests
- Consider GPU acceleration if processing large batches

---

**Issue**: MAE suddenly increases by >50%

**Cause**: Data distribution shift, new template themes, or corrupted input

**Solution**:
- Check input data quality (malformed coordinates)
- Analyze error distribution by template dimensions
- Consider model retraining with new data

---

**Issue**: Model loading fails

**Cause**: Missing model files or incorrect path

**Solution**:
- Verify all 9 files present in `xgboost_models/`
- Check file permissions (read access required)
- Verify XGBoost version compatibility (>= 3.1.0)

---

## Version History

| Version | Date | Changes | Performance |
|---------|------|---------|-------------|
| 1.0.0 | 2025-12-04 | Initial production release | R²=0.801, MAE=29.4px |

---

## Contact & Support

For technical support or questions:
- **Documentation**: This deployment guide
- **Model Card**: See `model_card.md` for model details
- **Code Repository**: [Link to repository]
- **Issue Tracker**: [Link to issue tracker]

---

**Status**: ✅ Production-Ready
**Last Updated**: December 4, 2025
