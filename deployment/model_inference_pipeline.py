"""
Production-Ready Inference Pipeline for Template Adaptation
Week 2, Days 5-7: Production Deployment

This module provides a production-ready inference pipeline for predicting element coordinates
during HTML5 banner template size adaptation using trained XGBoost models.

Features:
- Load trained XGBoost models from JSON
- Apply feature engineering pipeline
- Support batch and single-prediction modes
- Input validation and error handling
- Logging and monitoring hooks
- Fast inference (<50ms per element target)

Usage:
    from model_inference_pipeline import TemplateAdaptationInference

    # Initialize pipeline
    inference = TemplateAdaptationInference(models_dir='xgboost_models/')

    # Predict coordinates
    predictions = inference.predict(source_template, target_template, elements)
"""

import pandas as pd
import numpy as np
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import xgboost as xgb
from datetime import datetime

# Set output encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TemplateAdaptationInference:
    """
    Production inference pipeline for template adaptation.

    This class loads trained XGBoost models and provides a simple interface
    for predicting element coordinates when adapting templates to new sizes.
    """

    def __init__(self, models_dir: str = 'xgboost_models/'):
        """
        Initialize the inference pipeline.

        Args:
            models_dir: Directory containing trained XGBoost model files
        """
        self.models_dir = Path(models_dir)
        self.models = {}
        self.features = []
        self.element_types = ['container', 'text', 'image', 'shape']

        logger.info(f"Initializing TemplateAdaptationInference from {self.models_dir}")

        # Load models
        self._load_models()

        logger.info(f"✓ Inference pipeline ready with {len(self.models)} element types")

    def _load_models(self):
        """Load trained XGBoost models from JSON files"""
        # Load feature names
        feature_file = self.models_dir / 'visualization_app/feature_names.json'
        if not feature_file.exists():
            raise FileNotFoundError(f"Feature names file not found: {feature_file}")

        with open(feature_file, 'r') as f:
            feature_info = json.load(f)
            self.features = feature_info['features']

        logger.info(f"Loaded feature names: {len(self.features)} features")

        # Load models for each element type
        for elem_type in self.element_types:
            x_file = self.models_dir / f'{elem_type}_xgb_x.json'
            y_file = self.models_dir / f'{elem_type}_xgb_y.json'

            if x_file.exists() and y_file.exists():
                model_x = xgb.XGBRegressor()
                model_x.load_model(x_file)

                model_y = xgb.XGBRegressor()
                model_y.load_model(y_file)

                self.models[elem_type] = {
                    'model_x': model_x,
                    'model_y': model_y
                }

                logger.info(f"✓ Loaded models for: {elem_type}")
            else:
                logger.warning(f"⚠️  Missing model files for: {elem_type}")

        if not self.models:
            raise RuntimeError("No models loaded successfully")

    def _validate_template(self, template: Dict[str, Any], name: str = "template"):
        """
        Validate template structure.

        Args:
            template: Template dictionary
            name: Name for error messages

        Raises:
            ValueError: If template is invalid
        """
        required_keys = ['width', 'height', 'orientation']

        for key in required_keys:
            if key not in template:
                raise ValueError(f"Missing required key '{key}' in {name}")

        if template['width'] <= 0 or template['height'] <= 0:
            raise ValueError(f"Invalid dimensions in {name}: width={template['width']}, height={template['height']}")

        valid_orientations = ['landscape', 'portrait', 'square']
        if template['orientation'] not in valid_orientations:
            raise ValueError(f"Invalid orientation in {name}: {template['orientation']} (must be one of {valid_orientations})")

    def _validate_element(self, element: Dict[str, Any]):
        """
        Validate element structure.

        Args:
            element: Element dictionary

        Raises:
            ValueError: If element is invalid
        """
        required_keys = ['element_id', 'element_type']

        for key in required_keys:
            if key not in element:
                raise ValueError(f"Missing required key '{key}' in element")

        if element['element_type'] not in self.models:
            raise ValueError(f"Unknown element type: {element['element_type']} (available: {list(self.models.keys())})")

    def _create_features(self, source_template: Dict[str, Any],
                        target_template: Dict[str, Any],
                        element: Dict[str, Any]) -> Dict[str, float]:
        """
        Create feature dictionary from input data.

        Args:
            source_template: Source template info
            target_template: Target template info
            element: Element info

        Returns:
            Dictionary of features
        """
        # Extract base features
        source_width = source_template['width']
        source_height = source_template['height']
        target_width = target_template['width']
        target_height = target_template['height']

        # Calculate derived features
        source_aspect = source_width / source_height
        target_aspect = target_width / target_height
        scale_x = target_width / source_width
        scale_y = target_height / source_height
        aspect_change = target_aspect / source_aspect

        # Get element coordinates (may be None for relative-only elements)
        source_x = element.get('source_x', element.get('x'))
        source_y = element.get('source_y', element.get('y'))
        rel_x = element.get('rel_x')
        rel_y = element.get('rel_y')
        source_width_elem = element.get('source_width_elem', element.get('width'))
        source_height_elem = element.get('source_height_elem', element.get('height'))

        # Base features
        features = {
            'source_width': source_width,
            'source_height': source_height,
            'target_width': target_width,
            'target_height': target_height,
            'source_aspect_ratio': source_aspect,
            'target_aspect_ratio': target_aspect,
            'scale_x': scale_x,
            'scale_y': scale_y,
            'aspect_change': aspect_change,
            'source_x': source_x if source_x is not None else -999,
            'source_y': source_y if source_y is not None else -999,
            'rel_x': rel_x if rel_x is not None else -999,
            'rel_y': rel_y if rel_y is not None else -999,
            'source_width_elem': source_width_elem if source_width_elem is not None else -999,
            'source_height_elem': source_height_elem if source_height_elem is not None else -999,
        }

        # Derived features
        if rel_x is not None:
            features['pos_from_center_x'] = rel_x - 0.5
        else:
            features['pos_from_center_x'] = -999

        if rel_y is not None:
            features['pos_from_center_y'] = rel_y - 0.5
        else:
            features['pos_from_center_y'] = -999

        features['aspect_ratio_diff'] = target_aspect - source_aspect

        # Element area ratio
        if source_width_elem and source_height_elem and source_width and source_height:
            features['element_area_ratio'] = (source_width_elem * source_height_elem) / (source_width * source_height)
        else:
            features['element_area_ratio'] = -999

        # Interaction features
        features['scale_x_times_rel_x'] = scale_x * (rel_x if rel_x is not None else 0)
        features['scale_y_times_rel_y'] = scale_y * (rel_y if rel_y is not None else 0)
        features['aspect_change_times_rel_x'] = aspect_change * (rel_x if rel_x is not None else 0)
        features['aspect_change_times_rel_y'] = aspect_change * (rel_y if rel_y is not None else 0)
        features['source_area'] = source_width * source_height
        features['target_area'] = target_width * target_height
        features['area_ratio'] = (target_width * target_height) / (source_width * source_height)

        if source_width_elem and source_width:
            features['elem_to_container_width_ratio'] = source_width_elem / source_width
        else:
            features['elem_to_container_width_ratio'] = -999

        # One-hot encoding for orientation
        for orientation in ['landscape', 'portrait', 'square']:
            features[f'orient_{orientation}'] = 1 if source_template['orientation'] == orientation else 0

        # One-hot encoding for aspect_category (calculate from aspect_change)
        if aspect_change < 0.95:
            aspect_cat = 'decrease'
        elif aspect_change > 1.05:
            aspect_cat = 'increase'
        else:
            aspect_cat = 'same'

        for category in ['decrease', 'increase', 'same']:
            features[f'aspect_cat_{category}'] = 1 if aspect_cat == category else 0

        return features

    def _features_to_array(self, features: Dict[str, float]) -> np.ndarray:
        """
        Convert feature dictionary to array matching model's expected features.

        Args:
            features: Feature dictionary

        Returns:
            Numpy array of features in correct order
        """
        feature_vector = []

        for feat_name in self.features:
            if feat_name in features:
                feature_vector.append(features[feat_name])
            else:
                # Feature not present, use sentinel value
                feature_vector.append(-999)

        return np.array(feature_vector).reshape(1, -1)

    def predict_single(self, source_template: Dict[str, Any],
                      target_template: Dict[str, Any],
                      element: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict target coordinates for a single element.

        Args:
            source_template: Source template info (width, height, orientation)
            target_template: Target template info (width, height, orientation)
            element: Element info (element_id, element_type, coordinates, etc.)

        Returns:
            Dictionary with predicted target coordinates

        Raises:
            ValueError: If input data is invalid
        """
        # Validate inputs
        self._validate_template(source_template, "source_template")
        self._validate_template(target_template, "target_template")
        self._validate_element(element)

        elem_type = element['element_type']

        # Create features
        features = self._create_features(source_template, target_template, element)

        # Convert to array
        X = self._features_to_array(features)

        # Predict
        pred_x = self.models[elem_type]['model_x'].predict(X)[0]
        pred_y = self.models[elem_type]['model_y'].predict(X)[0]

        return {
            'element_id': element['element_id'],
            'element_type': elem_type,
            'target_x': float(pred_x),
            'target_y': float(pred_y)
        }

    def predict(self, source_template: Dict[str, Any],
               target_template: Dict[str, Any],
               elements: List[Dict[str, Any]],
               log_performance: bool = False) -> List[Dict[str, Any]]:
        """
        Predict target coordinates for multiple elements (batch prediction).

        Args:
            source_template: Source template info
            target_template: Target template info
            elements: List of elements to predict
            log_performance: If True, log inference time

        Returns:
            List of predictions with target coordinates

        Raises:
            ValueError: If input data is invalid
        """
        start_time = datetime.now()

        # Validate templates once
        self._validate_template(source_template, "source_template")
        self._validate_template(target_template, "target_template")

        predictions = []

        for element in elements:
            try:
                pred = self.predict_single(source_template, target_template, element)
                predictions.append(pred)
            except Exception as e:
                logger.error(f"Error predicting for element {element.get('element_id', 'unknown')}: {e}")
                # Continue with other elements
                predictions.append({
                    'element_id': element.get('element_id', 'unknown'),
                    'element_type': element.get('element_type', 'unknown'),
                    'error': str(e)
                })

        if log_performance:
            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
            logger.info(f"Inference time: {elapsed_ms:.1f}ms for {len(elements)} elements ({elapsed_ms/len(elements):.1f}ms per element)")

        return predictions

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded models.

        Returns:
            Dictionary with model metadata
        """
        return {
            'models_loaded': list(self.models.keys()),
            'n_features': len(self.features),
            'model_version': '1.0.0',
            'models_dir': str(self.models_dir)
        }


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def load_inference_pipeline(models_dir: str = 'xgboost_models/') -> TemplateAdaptationInference:
    """
    Convenience function to load the inference pipeline.

    Args:
        models_dir: Directory containing trained models

    Returns:
        Initialized TemplateAdaptationInference instance
    """
    return TemplateAdaptationInference(models_dir=models_dir)


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("TEMPLATE ADAPTATION INFERENCE PIPELINE - EXAMPLE")
    print("=" * 80)
    print()

    # Initialize pipeline
    print("Initializing inference pipeline...")
    inference = TemplateAdaptationInference(models_dir='xgboost_models/')

    # Example templates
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

    # Example elements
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
        {
            'element_id': 'headline',
            'element_type': 'text',
            'source_x': 150,
            'source_y': 100,
            'rel_x': 0.5,
            'rel_y': 0.4,
            'source_width_elem': 200,
            'source_height_elem': 30
        },
        {
            'element_id': 'background',
            'element_type': 'container',
            'source_x': 0,
            'source_y': 0,
            'rel_x': 0.0,
            'rel_y': 0.0,
            'source_width_elem': 300,
            'source_height_elem': 250
        }
    ]

    # Predict
    print(f"\nPredicting coordinates for {len(elements)} elements...")
    print(f"Source: {source_template['width']}x{source_template['height']}")
    print(f"Target: {target_template['width']}x{target_template['height']}")
    print()

    predictions = inference.predict(source_template, target_template, elements, log_performance=True)

    # Display results
    print("\nPredictions:")
    print("-" * 80)
    for pred in predictions:
        if 'error' in pred:
            print(f"❌ {pred['element_id']} ({pred['element_type']}): ERROR - {pred['error']}")
        else:
            print(f"✓ {pred['element_id']} ({pred['element_type']}): x={pred['target_x']:.1f}, y={pred['target_y']:.1f}")

    # Model info
    print("\n" + "=" * 80)
    print("MODEL INFORMATION")
    print("=" * 80)
    info = inference.get_model_info()
    for key, value in info.items():
        print(f"{key}: {value}")

    print("\n✓ Inference pipeline ready for production deployment")
    print()
