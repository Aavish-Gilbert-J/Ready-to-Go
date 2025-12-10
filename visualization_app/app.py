"""
Flask Application for Template Adaptation Visualization

Main web server providing:
- Template selection API
- XGBoost prediction with fallback strategies
- Side-by-side visualization interface
"""

import sys
from pathlib import Path

# Add parent directory to path to import model_inference_pipeline
sys.path.insert(0, str(Path(__file__).parent.parent))

from flask import Flask, render_template, request, jsonify
from deployment.model_inference_pipeline import TemplateAdaptationInference
from data_loader import TemplateDataLoader
from config import Config

# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

app = Flask(__name__)
app.config.from_object(Config)

# Initialize global instances (one-time at startup)
print("Initializing application...")
print(f"Models directory: {Config.MODELS_DIR}")
print(f"Templates JSON: {Config.TEMPLATES_JSON}")

try:
    inference_pipeline = TemplateAdaptationInference(models_dir=str(Config.MODELS_DIR))
    data_loader = TemplateDataLoader(templates_json_path=str(Config.TEMPLATES_JSON))
    print("✓ Application initialized successfully")
except Exception as e:
    print(f"❌ Initialization failed: {e}")
    raise


# ============================================================================
# FALLBACK STRATEGIES
# ============================================================================

def apply_fallbacks(predictions, elements, target_template):
    """
    Apply fallback strategies for missing data and edge cases.

    Args:
        predictions: Raw predictions from XGBoost models
        elements: Original element data
        target_template: Target template dimensions

    Returns:
        Enhanced predictions with fallback handling
    """
    enhanced = []

    for pred, elem in zip(predictions, elements):
        # Check if prediction has error (likely missing source coordinates)
        if 'error' in pred:
            if elem['element_type'] == 'button':
                # Rule-based button positioning (no XGBoost model for buttons)
                pred = rule_based_button_positioning(elem, target_template)
            else:
                # Relative positioning fallback
                pred = relative_positioning_fallback(elem, target_template)
        else:
            # XGBoost prediction successful
            pred['method'] = 'xgboost_primary'

        # Clip to canvas bounds (prevent elements outside template)
        pred['target_x'] = max(0, min(pred.get('target_x', 0), target_template['width']))
        pred['target_y'] = max(0, min(pred.get('target_y', 0), target_template['height']))

        # Check aspect ratio extremes (skip if element dimensions are missing)
        source_w = elem.get('source_width_elem') or 100
        source_h = elem.get('source_height_elem') or 100
        aspect_change = (target_template['width'] / target_template['height']) / \
                       (source_w / source_h)
        if aspect_change > 10 or aspect_change < 0.1:
            pred['warning'] = 'extreme_aspect_change'

        enhanced.append(pred)

    return enhanced


def rule_based_button_positioning(element, target_template):
    """
    Rule-based positioning for button elements.

    Buttons don't have XGBoost model (insufficient training data).
    Use heuristic based on relative position.

    Args:
        element: Element data
        target_template: Target template dimensions

    Returns:
        Predicted coordinates with metadata
    """
    rel_y = element.get('rel_y') or 0.8

    if rel_y > 0.6:  # Bottom CTA button
        target_x = target_template['width'] * 0.5
        target_y = target_template['height'] * 0.8
    else:  # Top/nav button
        target_x = target_template['width'] * 0.85
        target_y = target_template['height'] * 0.1

    return {
        'element_id': element['element_id'],
        'element_type': 'button',
        'target_x': target_x,
        'target_y': target_y,
        'method': 'rule_based',
        'note': 'button_positioning_heuristic'
    }


def relative_positioning_fallback(element, target_template):
    """
    Fallback for elements without absolute coordinates.

    Uses relative positioning (rel_x/rel_y) to estimate target coordinates.

    Args:
        element: Element data
        target_template: Target template dimensions

    Returns:
        Predicted coordinates with metadata
    """
    rel_x = element.get('rel_x') or 0.5
    rel_y = element.get('rel_y') or 0.5

    return {
        'element_id': element['element_id'],
        'element_type': element['element_type'],
        'target_x': rel_x * target_template['width'],
        'target_y': rel_y * target_template['height'],
        'method': 'relative_fallback',
        'note': 'missing_absolute_coordinates'
    }


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/')
def index():
    """Serve main visualization interface"""
    return render_template('index.html')


@app.route('/api/templates')
def get_templates():
    """
    Get list of all available templates.

    Returns first 100 templates for UI dropdown.
    """
    try:
        template_ids = data_loader.get_all_template_ids()

        # Limit to 100 for performance (dropdown would be too large otherwise)
        return jsonify({
            'templates': template_ids[:100],
            'total_count': len(template_ids)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/template/<template_id>')
def get_template_details(template_id):
    """
    Get detailed metadata for a specific template.

    Args:
        template_id: Template identifier (URL parameter)

    Returns:
        Template metadata including dimensions and element count
    """
    try:
        template = data_loader.get_template_by_id(template_id)

        if not template:
            return jsonify({'error': f'Template not found: {template_id}'}), 404

        container = template.get('container', {})
        elements = template.get('elements', [])

        return jsonify({
            'template_id': template_id,
            'source_width': container.get('width'),
            'source_height': container.get('height'),
            'orientation': container.get('orientation', 'landscape'),
            'element_count': len(elements),
            'theme_name': template.get('theme_name'),
            'template_type': template.get('template_type')
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def predict_coordinates():
    """
    Predict element coordinates for target dimensions.

    Expects JSON body:
    {
        "template_id": "Business_School_PictureLed4_1024x768",
        "target_width": 728,
        "target_height": 90
    }

    Returns:
        JSON with source template, target template, and predicted coordinates
    """
    try:
        data = request.json

        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400

        template_id = data.get('template_id')
        target_width = int(data.get('target_width', 0))
        target_height = int(data.get('target_height', 0))

        if not template_id:
            return jsonify({'error': 'Missing template_id'}), 400

        if target_width <= 0 or target_height <= 0:
            return jsonify({'error': 'Invalid target dimensions'}), 400

        # Load source template
        template = data_loader.get_template_by_id(template_id)

        if not template:
            return jsonify({'error': f'Template not found: {template_id}'}), 404

        container = template.get('container', {})

        # Build source template dict
        source_template = {
            'width': container.get('width'),
            'height': container.get('height'),
            'orientation': container.get('orientation', 'landscape')
        }

        # Build target template dict
        target_orientation = 'landscape' if target_width > target_height else \
                           'portrait' if target_height > target_width else 'square'

        target_template = {
            'width': target_width,
            'height': target_height,
            'orientation': target_orientation
        }

        # Prepare elements for prediction
        elements = data_loader.prepare_elements_for_prediction(template_id)

        if not elements:
            return jsonify({'error': 'No elements found in template'}), 404

        # Predict using XGBoost models
        predictions = inference_pipeline.predict(
            source_template,
            target_template,
            elements,
            log_performance=True
        )

        # Apply fallback strategies for missing data
        enhanced_predictions = apply_fallbacks(predictions, elements, target_template)

        return jsonify({
            'source_template': source_template,
            'target_template': target_template,
            'predictions': enhanced_predictions,
            'source_elements': elements,
            'metadata': {
                'template_id': template_id,
                'element_count': len(elements),
                'prediction_count': len(enhanced_predictions)
            }
        })

    except ValueError as e:
        return jsonify({'error': f'Invalid input: {str(e)}'}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/api/common-sizes')
def get_common_sizes():
    """Get list of common banner sizes for quick selection"""
    return jsonify({
        'sizes': Config.COMMON_SIZES
    })


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error'}), 500


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("TEMPLATE ADAPTATION VISUALIZER")
    print("=" * 80)
    print(f"Server starting on http://{Config.HOST}:{Config.PORT}")
    print(f"Loaded {len(data_loader.get_all_template_ids())} templates")
    print(f"XGBoost models: {len(inference_pipeline.models)} element types")
    print("=" * 80 + "\n")

    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG
    )
