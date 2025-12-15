"""
Configuration for Template Visualization Interface
"""

from pathlib import Path


class Config:
    """Application configuration"""

    # Paths
    BASE_DIR = Path(__file__).parent.parent

    # Neural model paths
    NEURAL_MODEL_PATH = BASE_DIR / 'neural_models' / 'training' / 'checkpoints' / 'best_model.pth'
    MODEL_CONFIG_PATH = BASE_DIR / 'neural_models' / 'configs' / 'model_config.yaml'

    # Template data
    TEMPLATES_JSON = BASE_DIR / 'data' / 'raw' / 'templates_full.json'

    # Canvas settings
    MAX_CANVAS_WIDTH = 800
    MAX_CANVAS_HEIGHT = 600

    # Element colors (matching frontend JavaScript)
    ELEMENT_COLORS = {
        'container': '#3498db',  # Blue
        'text': '#2ecc71',       # Green
        'image': '#e74c3c',      # Red
        'shape': '#9b59b6',      # Purple
        'button': '#f39c12'      # Orange
    }

    # Common banner sizes for quick selection
    COMMON_SIZES = [
        {'name': 'Medium Rectangle', 'width': 300, 'height': 250},
        {'name': 'Leaderboard', 'width': 728, 'height': 90},
        {'name': 'Wide Skyscraper', 'width': 160, 'height': 600},
        {'name': 'Billboard', 'width': 970, 'height': 250},
        {'name': 'Large Mobile Banner', 'width': 320, 'height': 100},
        {'name': 'Half Page', 'width': 300, 'height': 600},
    ]

    # Flask settings
    DEBUG = True
    HOST = '0.0.0.0'
    PORT = 5002
