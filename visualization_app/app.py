"""
Flask Application for Template Adaptation Visualization

Main web server providing:
- Template selection API
- Neural LayoutTransformer prediction
- Side-by-side visualization interface
"""

import sys
from pathlib import Path

# Add parent directory to path to import neural model
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'neural_models'))

from flask import Flask, render_template, request, jsonify
from inference.neural_inference import NeuralLayoutInference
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
print(f"Neural model: {Config.NEURAL_MODEL_PATH}")
print(f"Model config: {Config.MODEL_CONFIG_PATH}")
print(f"Templates JSON: {Config.TEMPLATES_JSON}")

try:
    inference_pipeline = NeuralLayoutInference(
        model_path=str(Config.NEURAL_MODEL_PATH),
        config_path=str(Config.MODEL_CONFIG_PATH)
    )
    data_loader = TemplateDataLoader(templates_json_path=str(Config.TEMPLATES_JSON))
    print("✓ Application initialized successfully")
except Exception as e:
    print(f"❌ Initialization failed: {e}")
    raise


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

        # DEBUG: Log source elements
        print(f"\nSource elements for {template_id}:")
        for elem in elements[:2]:  # Show first 2
            print(f"  {elem['element_id']}: pos=({elem['source_x']:.1f}, {elem['source_y']:.1f}), " +
                  f"size={elem['source_width_elem']:.1f}x{elem['source_height_elem']:.1f}")

        # Predict using neural LayoutTransformer model
        predictions = inference_pipeline.predict(
            source_template,
            target_template,
            elements
        )

        # DEBUG: Log prediction details
        print(f"\n{'='*80}")
        print(f"PREDICTION REQUEST: {template_id}")
        print(f"Source: {source_template['width']}x{source_template['height']}")
        print(f"Target: {target_template['width']}x{target_template['height']}")
        print(f"Elements: {len(elements)}")
        print(f"Predictions: {len(predictions)}")
        if predictions:
            print(f"\nFirst prediction:")
            pred = predictions[0]
            print(f"  ID: {pred.get('element_id')}")
            print(f"  Type: {pred.get('element_type')}")
            print(f"  Position: ({pred.get('target_x'):.2f}, {pred.get('target_y'):.2f})")
            print(f"  Size: {pred.get('target_w'):.2f} x {pred.get('target_h'):.2f}")
            print(f"  Method: {pred.get('method')}")
        print(f"{'='*80}\n")

        return jsonify({
            'source_template': source_template,
            'target_template': target_template,
            'predictions': predictions,
            'source_elements': elements,
            'metadata': {
                'template_id': template_id,
                'element_count': len(elements),
                'prediction_count': len(predictions),
                'model_type': 'neural_transformer'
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
    print(f"Neural model loaded: LayoutTransformer ({inference_pipeline._count_parameters():,} params)")
    print("=" * 80 + "\n")

    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG
    )
