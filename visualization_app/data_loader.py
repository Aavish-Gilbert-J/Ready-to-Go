"""
Template Data Loader for Visualization Interface

Loads and caches template metadata from templates_full.json for fast lookups.
Provides utilities for extracting element data in format expected by XGBoost inference pipeline.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any


class TemplateDataLoader:
    """Load and cache template metadata for visualization interface"""

    def __init__(self, templates_json_path: str):
        """
        Initialize template data loader.

        Args:
            templates_json_path: Path to templates_full.json file
        """
        self.templates_json_path = Path(templates_json_path)
        self.templates_full = self._load_json()
        self.template_index = self._build_index()

        print(f"✓ Loaded {len(self.template_index)} templates from {self.templates_json_path.name}")

    def _load_json(self) -> List[Dict]:
        """Load templates_full.json"""
        if not self.templates_json_path.exists():
            raise FileNotFoundError(f"Template file not found: {self.templates_json_path}")

        with open(self.templates_json_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _build_index(self) -> Dict[str, Dict]:
        """Build fast lookup index by template_id"""
        index = {}

        for template in self.templates_full:
            template_id = template.get('template_id')
            if template_id:
                index[template_id] = template

        return index

    def get_template_by_id(self, template_id: str) -> Optional[Dict]:
        """
        Get template metadata by ID.

        Args:
            template_id: Unique template identifier

        Returns:
            Template dictionary or None if not found
        """
        return self.template_index.get(template_id)

    def get_all_template_ids(self) -> List[str]:
        """
        Get list of all available template IDs.

        Returns:
            Sorted list of template IDs
        """
        return sorted(self.template_index.keys())

    def get_templates_by_theme(self, theme_name: str) -> List[Dict]:
        """
        Filter templates by theme name.

        Args:
            theme_name: Theme name to filter by

        Returns:
            List of templates matching the theme
        """
        return [t for t in self.templates_full
                if t.get('theme_name') == theme_name]

    def get_all_themes(self) -> List[str]:
        """
        Get list of all unique theme names.

        Returns:
            Sorted list of theme names
        """
        themes = set()
        for template in self.templates_full:
            theme = template.get('theme_name')
            if theme:
                themes.add(theme)
        return sorted(themes)

    def prepare_elements_for_prediction(self, template_id: str) -> List[Dict[str, Any]]:
        """
        Extract elements from template in format expected by neural inference pipeline.

        Only includes elements with complete bounding box data (valid x, y, width, height).
        Elements with missing or invalid dimensions are filtered out to prevent
        "ghost boxes" in visualization.

        Args:
            template_id: Template identifier

        Returns:
            List of element dictionaries with complete coordinates and metadata
        """
        template = self.get_template_by_id(template_id)
        if not template:
            return []

        elements = []
        filtered_count = 0

        for elem in template.get('elements', []):
            bbox = elem.get('bounding_box', {})
            rel_pos = elem.get('relative_position', {})

            # SKIP elements without complete bounding box data
            # This prevents rendering default 50x50 "ghost boxes" in the UI
            x = bbox.get('x')
            y = bbox.get('y')
            width = bbox.get('width')
            height = bbox.get('height')

            if (x is None or y is None or
                width is None or height is None or
                width <= 0 or height <= 0):
                filtered_count += 1
                continue  # Skip incomplete elements

            # Convert to inference pipeline format (only valid elements)
            element_dict = {
                'element_id': elem.get('element_id', 'unknown'),
                'element_type': elem.get('element_type', 'container'),
                'source_x': x,
                'source_y': y,
                'source_width_elem': width,
                'source_height_elem': height,
                'rel_x': rel_pos.get('x_percent', 0) / 100.0 if rel_pos.get('x_percent') is not None else 0.5,
                'rel_y': rel_pos.get('y_percent', 0) / 100.0 if rel_pos.get('y_percent') is not None else 0.5,
            }

            elements.append(element_dict)

        if filtered_count > 0:
            print(f"  Filtered {filtered_count} elements with incomplete bbox data from {template_id}")

        return elements

    def get_template_summary(self, template_id: str) -> Optional[Dict[str, Any]]:
        """
        Get summary information about a template.

        Args:
            template_id: Template identifier

        Returns:
            Dictionary with template summary or None if not found
        """
        template = self.get_template_by_id(template_id)
        if not template:
            return None

        container = template.get('container', {})
        elements = template.get('elements', [])

        # Count elements by type
        element_counts = {}
        for elem in elements:
            elem_type = elem.get('element_type', 'unknown')
            element_counts[elem_type] = element_counts.get(elem_type, 0) + 1

        return {
            'template_id': template_id,
            'theme_name': template.get('theme_name'),
            'template_type': template.get('template_type'),
            'source_width': container.get('width'),
            'source_height': container.get('height'),
            'orientation': container.get('orientation', 'landscape'),
            'element_count': len(elements),
            'element_counts_by_type': element_counts
        }


# Example usage for testing
if __name__ == "__main__":
    import sys

    # Test the data loader
    loader = TemplateDataLoader(templates_json_path='../templates_full.json')

    # Get first 5 template IDs
    template_ids = loader.get_all_template_ids()[:5]
    print(f"\nFirst 5 templates: {template_ids}")

    # Get summary for first template
    if template_ids:
        summary = loader.get_template_summary(template_ids[0])
        print(f"\nSummary for {template_ids[0]}:")
        for key, value in summary.items():
            print(f"  {key}: {value}")

        # Prepare elements for prediction
        elements = loader.prepare_elements_for_prediction(template_ids[0])
        print(f"\nElements prepared: {len(elements)}")
        if elements:
            print(f"First element: {elements[0]}")
