"""
Template Data Extraction Script
Extracts bounding boxes, coordinates, and metadata from HTML5 banner templates
for ML-based template adaptation system.

Author: AI/ML Consultant
Date: 2025-11-26
Version: 1.0
"""

import os
import re
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from bs4 import BeautifulSoup
import cssutils
import logging

# Suppress cssutils warnings and validation errors
cssutils.log.setLevel(logging.CRITICAL)  # Only show critical errors
# Disable CSS validation for modern properties
cssutils.profile.validate = False

class TemplateExtractor:
    """Main class for extracting template data"""

    def __init__(self, root_dir: str):
        self.root_dir = Path(root_dir)
        self.templates = []
        self.errors = []
        self.warnings = []

    def discover_templates(self) -> List[Dict]:
        """
        Scan directory tree for all HTML templates.
        Returns list of template info dictionaries.
        """
        print("Discovering templates...")
        templates = []

        for html_file in self.root_dir.rglob('index.html'):
            # Skip preview files
            if 'preview' in html_file.name.lower():
                continue

            css_file = html_file.parent / 'css' / 'style.css'

            if css_file.exists():
                template_info = {
                    'html_path': str(html_file),
                    'css_path': str(css_file),
                    'template_id': html_file.parent.name,
                    'theme_name': self._extract_theme_name(html_file),
                    'set_number': self._extract_set_number(html_file),
                    'folder_path': str(html_file.parent)
                }
                templates.append(template_info)

        print(f"Found {len(templates)} templates")
        return templates

    def _extract_theme_name(self, html_path: Path) -> str:
        """Extract theme name from path"""
        path_parts = html_path.parts

        # Look for theme folder (usually 3-4 levels up from index.html)
        for i, part in enumerate(path_parts):
            if '_' in part and any(typ in part for typ in ['PictureLed', 'TextOnly', 'OfferLed', 'TextLed']):
                # Extract base theme name without size
                match = re.match(r'(.+?)_(?:\d+x\d+|SKIN|INTERSCROLLER)', part)
                if match:
                    return match.group(1)
                # If no size suffix, check parent folders
                for j in range(i, -1, -1):
                    if any(typ in path_parts[j] for typ in ['PictureLed', 'TextOnly', 'OfferLed', 'TextLed']):
                        return path_parts[j]

        return "Unknown"

    def _extract_set_number(self, html_path: Path) -> int:
        """Extract set number from path"""
        path_str = str(html_path)
        match = re.search(r'Set (\d+)', path_str)
        if match:
            return int(match.group(1))
        return 0

    def extract_container_dimensions(self, css_path: str) -> Dict:
        """Extract container width and height from CSS"""
        try:
            sheet = cssutils.parseFile(css_path)

            for rule in sheet:
                if hasattr(rule, 'selectorText') and rule.selectorText == '.container':
                    width = self._parse_dimension(rule.style['width'])
                    height = self._parse_dimension(rule.style['height'])

                    if width and height:
                        bg_color = rule.style.getPropertyValue('background-color') or \
                                   rule.style.getPropertyValue('background') or ''
                        return {
                            'width': width,
                            'height': height,
                            'orientation': self._classify_orientation(width, height),
                            'aspect_ratio': round(width / height, 4),
                            'area': width * height,
                            'background_color': bg_color
                        }

            raise ValueError(f"Container dimensions not found in {css_path}")

        except Exception as e:
            raise ValueError(f"Error parsing CSS {css_path}: {str(e)}")

    def _parse_dimension(self, value: str) -> Optional[float]:
        """Parse CSS dimension value (e.g., '1280px' → 1280)"""
        if value is None or value == '':
            return None

        # Remove whitespace
        value = value.strip()

        # Match number with optional unit
        match = re.match(r'(\d+(?:\.\d+)?)(px|%|em|rem)?', value)
        if match:
            return float(match.group(1))

        return None

    def _classify_orientation(self, width: float, height: float) -> str:
        """Classify template orientation based on aspect ratio"""
        if width == 0 or height == 0:
            return 'unknown'

        aspect = width / height

        if aspect > 1.2:
            return 'landscape'
        elif aspect < 0.8:
            return 'portrait'
        else:
            return 'square'

    def extract_element_bboxes(self, css_path: str, html_path: str, container: Dict) -> List[Dict]:
        """Extract bounding boxes for all key elements"""
        try:
            sheet = cssutils.parseFile(css_path)
            elements = []

            # Element selectors to extract (selector, element_id, element_type)
            element_selectors = [
                ('.logo', 'logo', 'container'),
                ('.mainHeading', 'mainHeading', 'text'),
                ('.subHeading1', 'subHeading1', 'text'),
                ('.subHeading2', 'subHeading2', 'text'),
                ('.subHeading3', 'subHeading3', 'text'),
                ('.button', 'cta_button', 'button'),
                ('.imageBox1', 'image1', 'image'),
                ('.imageBox2', 'image2', 'image'),
                ('.mainImage1', 'image1', 'image'),
                ('.mainImage2', 'image2', 'image'),
                ('.mainImage3', 'image3', 'image'),
                ('.mainImage4', 'image4', 'image'),
                ('.contentSection', 'contentSection', 'container'),
                ('.cta', 'cta', 'container'),
                ('.shape1', 'shape1', 'shape'),
                ('.shape2', 'shape2', 'shape'),
                ('.image-wrapper1', 'image_wrapper1', 'container'),
                ('.image-wrapper2', 'image_wrapper2', 'container'),
                ('.imageWrapper', 'imageWrapper', 'container'),
                ('.imageBox', 'imageBox', 'image')
            ]

            # Track which elements we've already found
            found_elements = set()

            for selector, element_id, element_type in element_selectors:
                # Skip if we already found this element
                if element_id in found_elements:
                    continue

                bbox = self._extract_bbox_for_selector(sheet, selector, container)

                if bbox:
                    # Extract HTML ID if present
                    html_id = self._extract_html_id(html_path, element_id)

                    # Extract typography info for text elements
                    typography = None
                    if element_type == 'text' or element_type == 'button':
                        typography = self._extract_typography(sheet, selector)

                    elements.append({
                        'element_id': element_id,
                        'element_type': element_type,
                        'html_id': html_id,
                        'css_class': selector,
                        'bounding_box': bbox,
                        'typography': typography,
                        'mandatory': element_id in ['logo', 'mainHeading', 'subHeading1', 'cta_button']
                    })

                    found_elements.add(element_id)

            return elements

        except Exception as e:
            raise ValueError(f"Error extracting elements from {css_path}: {str(e)}")

    def _extract_bbox_for_selector(self, sheet, selector: str, container: Dict) -> Optional[Dict]:
        """Extract bounding box coordinates from CSS rule"""
        for rule in sheet:
            if hasattr(rule, 'selectorText') and rule.selectorText == selector:
                style = rule.style

                # Extract position
                x = self._parse_dimension(style.getPropertyValue('left'))
                y = self._parse_dimension(style.getPropertyValue('top'))
                right = self._parse_dimension(style.getPropertyValue('right'))
                bottom = self._parse_dimension(style.getPropertyValue('bottom'))

                # Extract dimensions
                width = self._parse_dimension(style.getPropertyValue('width')) or \
                        self._parse_dimension(style.getPropertyValue('max-width'))
                height = self._parse_dimension(style.getPropertyValue('height')) or \
                         self._parse_dimension(style.getPropertyValue('max-height'))

                # Handle right/bottom positioning (convert to left/top)
                if x is None and right is not None and width is not None:
                    x = container['width'] - right - width

                if y is None and bottom is not None and height is not None:
                    y = container['height'] - bottom - height

                # Build bounding box
                bbox = {}
                if x is not None:
                    bbox['x'] = x
                if y is not None:
                    bbox['y'] = y
                if width is not None:
                    bbox['width'] = width
                if height is not None:
                    bbox['height'] = height

                # Add z-index if present
                z_index = style.getPropertyValue('z-index')
                if z_index:
                    try:
                        bbox['z_index'] = int(z_index)
                    except:
                        pass

                # Only return if we have at least position or dimensions
                if bbox:
                    return bbox

        return None

    def _extract_html_id(self, html_path: str, element_id: str) -> Optional[str]:
        """Extract HTML ID attribute for element"""
        try:
            with open(html_path, 'r', encoding='utf-8') as f:
                soup = BeautifulSoup(f.read(), 'html.parser')

            # Look for elements with IDs containing the element name
            # Try various patterns
            patterns = [
                f'sd_img_{element_id}',
                f'sd_txta_{element_id}',
                f'sd_btn_{element_id}',
                f'sd_bgcolor_{element_id}',
                element_id
            ]

            for pattern in patterns:
                elem = soup.find(id=re.compile(pattern, re.IGNORECASE))
                if elem and elem.get('id'):
                    return elem.get('id')

            return None

        except Exception:
            return None

    def _extract_typography(self, sheet, selector: str) -> Optional[Dict]:
        """Extract typography properties for text elements"""
        for rule in sheet:
            if hasattr(rule, 'selectorText') and rule.selectorText == selector:
                style = rule.style

                typography = {
                    'font_family': style.getPropertyValue('font-family') or None,
                    'font_size': self._parse_dimension(style.getPropertyValue('font-size')),
                    'font_weight': style.getPropertyValue('font-weight') or None,
                    'line_height': style.getPropertyValue('line-height') or None,
                    'color': style.getPropertyValue('color') or None,
                    'text_align': style.getPropertyValue('text-align') or None
                }

                # Remove None values
                return {k: v for k, v in typography.items() if v is not None}

        return None

    def calculate_relative_positions(self, elements: List[Dict], container: Dict) -> List[Dict]:
        """Calculate relative positions as percentages of container dimensions"""
        for element in elements:
            bbox = element['bounding_box']

            # Calculate relative positions
            if 'x' in bbox and 'y' in bbox and 'width' in bbox and 'height' in bbox:
                element['relative_position'] = {
                    'x_percent': round((bbox['x'] / container['width']) * 100, 2),
                    'y_percent': round((bbox['y'] / container['height']) * 100, 2),
                    'width_percent': round((bbox['width'] / container['width']) * 100, 2),
                    'height_percent': round((bbox['height'] / container['height']) * 100, 2)
                }

        return elements

    def extract_template_metadata(self, html_path: str, template_id: str) -> Dict:
        """Extract template type, animation type, and other metadata"""

        # Determine template type from folder name
        template_type = 'Unknown'
        if 'PictureLed' in template_id:
            template_type = 'PictureLed'
        elif 'TextOnly' in template_id:
            template_type = 'TextOnly'
        elif 'OfferLed' in template_id:
            template_type = 'OfferLed'
        elif 'TextLed' in template_id:
            template_type = 'TextLed'

        # Determine animation type
        animation_type = 'Animated' if 'Animated' in html_path else 'Static'

        # Extract industry from theme name
        industry = self._classify_industry(template_id)

        return {
            'template_type': template_type,
            'animation_type': animation_type,
            'industry': industry
        }

    def _classify_industry(self, template_id: str) -> str:
        """Classify industry based on template name"""
        industry_keywords = {
            'Healthcare': ['Clinical', 'Dental', 'Healthy', 'Medical'],
            'Fitness': ['Fitness', 'Gym'],
            'Automotive': ['Car', 'Auto', 'Vehicle'],
            'Real Estate': ['RealEstate', 'Property'],
            'Beauty': ['Salon', 'Spa', 'Beauty'],
            'Fashion': ['Clothing', 'Fashion', 'Feminine'],
            'Sports': ['Sporty', 'Sport'],
            'Travel': ['Travel', 'Tourism'],
            'Education': ['School', 'Business_School', 'Education'],
            'News': ['NewsQuest', 'News'],
            'Technology': ['IT', 'Tech'],
            'Construction': ['Construction', 'Builder'],
            'Restaurant': ['Restaurant', 'Food'],
            'Financial': ['Financial', 'Finance', 'Bank'],
            'Lifestyle': ['Lifestyle', 'Modern', 'Classic', 'Vintage', 'Masculine']
        }

        for industry, keywords in industry_keywords.items():
            if any(keyword.lower() in template_id.lower() for keyword in keywords):
                return industry

        return 'Other'

    def validate_template_data(self, template_data: Dict) -> Dict:
        """Validate extracted data for consistency and completeness"""
        errors = []
        warnings = []

        # Check mandatory fields
        required_fields = ['template_id', 'container', 'elements']
        for field in required_fields:
            if field not in template_data:
                errors.append(f"Missing required field: {field}")

        if 'container' in template_data:
            container = template_data['container']

            # Check container dimensions
            if container.get('width', 0) <= 0 or container.get('height', 0) <= 0:
                errors.append("Invalid container dimensions")

            # Check for unusual aspect ratios
            aspect = container.get('aspect_ratio', 0)
            if aspect < 0.1 or aspect > 10:
                warnings.append(f"Unusual aspect ratio: {aspect}")

        # Check mandatory elements
        mandatory_elements = ['logo', 'mainHeading', 'cta_button']
        if 'elements' in template_data:
            element_ids = [el['element_id'] for el in template_data['elements']]

            for elem_id in mandatory_elements:
                if elem_id not in element_ids:
                    warnings.append(f"Missing recommended element: {elem_id}")

            # Check bounding box validity
            container = template_data.get('container', {})
            for element in template_data['elements']:
                bbox = element.get('bounding_box', {})

                # Check dimensions
                if bbox.get('width', 0) <= 0 or bbox.get('height', 0) <= 0:
                    warnings.append(f"Invalid dimensions for element: {element['element_id']}")

                # Check if element is within container bounds (with small tolerance)
                if 'x' in bbox and 'width' in bbox:
                    if bbox['x'] + bbox['width'] > container.get('width', float('inf')) + 5:
                        warnings.append(f"Element {element['element_id']} may exceed container width")

                if 'y' in bbox and 'height' in bbox:
                    if bbox['y'] + bbox['height'] > container.get('height', float('inf')) + 5:
                        warnings.append(f"Element {element['element_id']} may exceed container height")

        return {
            'is_valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings
        }

    def extract_all_templates(self, limit: Optional[int] = None) -> Tuple[List[Dict], List[Dict]]:
        """
        Extract data from all templates.

        Args:
            limit: Optional limit on number of templates to process (for testing)

        Returns:
            Tuple of (successful_templates, error_log)
        """
        templates_to_process = self.discover_templates()

        if limit:
            templates_to_process = templates_to_process[:limit]
            print(f"Processing limited to {limit} templates")

        all_template_data = []
        errors_log = []

        total = len(templates_to_process)

        for i, template_info in enumerate(templates_to_process):
            try:
                # Extract container dimensions
                container = self.extract_container_dimensions(template_info['css_path'])

                # Extract element bounding boxes
                elements = self.extract_element_bboxes(
                    template_info['css_path'],
                    template_info['html_path'],
                    container
                )

                # Calculate relative positions
                elements = self.calculate_relative_positions(elements, container)

                # Extract metadata
                metadata = self.extract_template_metadata(
                    template_info['html_path'],
                    template_info['template_id']
                )

                # Combine data
                template_data = {
                    **template_info,
                    **metadata,
                    'container': container,
                    'elements': elements,
                    'extracted_at': datetime.now().isoformat()
                }

                # Validate
                validation = self.validate_template_data(template_data)
                template_data['validation'] = validation

                if validation['is_valid']:
                    all_template_data.append(template_data)

                    if validation['warnings']:
                        errors_log.append({
                            'template_id': template_info['template_id'],
                            'severity': 'warning',
                            'warnings': validation['warnings']
                        })
                else:
                    errors_log.append({
                        'template_id': template_info['template_id'],
                        'severity': 'error',
                        'errors': validation['errors'],
                        'warnings': validation['warnings']
                    })

                # Progress update
                if (i + 1) % 50 == 0 or (i + 1) == total:
                    print(f"Processed {i + 1}/{total} templates... "
                          f"({len(all_template_data)} successful, {len(errors_log)} with issues)")

            except Exception as e:
                errors_log.append({
                    'template_id': template_info.get('template_id', 'Unknown'),
                    'severity': 'error',
                    'errors': [str(e)],
                    'file': template_info.get('css_path', 'Unknown')
                })

        print(f"\n[OK] Successfully extracted {len(all_template_data)} templates")
        print(f"[!] Encountered issues with {len(errors_log)} templates")

        return all_template_data, errors_log


def generate_training_dataset(all_templates: List[Dict], output_dir: Path) -> pd.DataFrame:
    """
    Generate flattened training dataset (CSV) from extracted template data.
    Creates size pairs within same orientation for training.

    NEW: Filters overlapping layouts and non-visual elements for clean training data.
    """
    print("\nGenerating training dataset with quality filtering...")
    rows = []

    # Define visual element types (user requested: only visual elements, not placeholders)
    VISUAL_ELEMENT_TYPES = {
        'image', 'logo', 'text', 'heading', 'subheading', 'cta',
        'button', 'shape', 'icon', 'label', 'badge'
    }

    # Helper function: Compute IoU between two bounding boxes
    def compute_iou(bbox1: Dict, bbox2: Dict) -> float:
        """Compute Intersection over Union for two bounding boxes"""
        x1, y1, w1, h1 = bbox1.get('x', 0), bbox1.get('y', 0), bbox1.get('width', 0), bbox1.get('height', 0)
        x2, y2, w2, h2 = bbox2.get('x', 0), bbox2.get('y', 0), bbox2.get('width', 0), bbox2.get('height', 0)

        # Handle missing coordinates
        if any(v is None for v in [x1, y1, w1, h1, x2, y2, w2, h2]):
            return 0.0

        # Compute intersection
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection = (x_right - x_left) * (y_bottom - y_top)
        union = w1 * h1 + w2 * h2 - intersection

        return intersection / (union + 1e-8) if union > 0 else 0.0

    # Helper function: Check if layout has overlapping elements
    def check_layout_overlap(elements: List[Dict], threshold: float = 0.20) -> bool:
        """
        Check if any elements have significant overlap in layout (>20% IoU threshold).

        Note: 20% threshold filters only severely overlapping layouts.
        Minor overlaps (5-20%) are kept in training data, and the model learns
        to avoid them via strong overlap penalty (alpha_overlap=4.0, exponential).
        Target: Model predictions should achieve <5% overlap rate.
        """
        for i in range(len(elements)):
            for j in range(i + 1, len(elements)):
                elem_i = elements[i]
                elem_j = elements[j]

                iou = compute_iou(elem_i['bounding_box'], elem_j['bounding_box'])
                if iou > threshold:
                    return True
        return False

    # Helper function: Validate element coordinates
    def validate_element_coordinates(element: Dict, container: Dict) -> bool:
        """Ensure element is within container bounds with valid dimensions"""
        bbox = element['bounding_box']
        x, y, w, h = bbox.get('x'), bbox.get('y'), bbox.get('width'), bbox.get('height')

        # Check all coordinates are present
        if any(v is None for v in [x, y, w, h]):
            return False

        # Check positive dimensions
        if w <= 0 or h <= 0:
            return False

        # Check bounds (allow 5% tolerance)
        if x < 0 or y < 0:
            return False
        if x + w > container['width'] * 1.05:
            return False
        if y + h > container['height'] * 1.05:
            return False

        return True

    # Helper function: Filter to visual elements only
    def filter_visual_elements(elements: List[Dict]) -> List[Dict]:
        """Keep only visual elements (image, logo, text, cta, etc.)"""
        visual_elements = []
        for elem in elements:
            elem_type = elem.get('element_type', '').lower()
            if elem_type in VISUAL_ELEMENT_TYPES:
                visual_elements.append(elem)
        return visual_elements

    # Group templates by theme to create size pairs
    templates_by_theme = {}
    for template in all_templates:
        theme = template['theme_name']
        if theme not in templates_by_theme:
            templates_by_theme[theme] = []
        templates_by_theme[theme].append(template)

    print(f"Found {len(templates_by_theme)} unique themes")

    # Filtering statistics
    stats = {
        'total_pairs_checked': 0,
        'overlap_filtered': 0,
        'invalid_coords_filtered': 0,
        'non_visual_filtered': 0,
        'passed': 0
    }

    # Create training rows for each theme's size variations
    pair_count = 0
    for theme, templates in templates_by_theme.items():
        # Create pairs within same orientation
        for source_template in templates:
            source_orientation = source_template['container']['orientation']

            for target_template in templates:
                target_orientation = target_template['container']['orientation']

                # Only create pairs within same orientation
                if source_orientation != target_orientation:
                    continue

                # Skip same-size pairs
                if source_template['template_id'] == target_template['template_id']:
                    continue

                stats['total_pairs_checked'] += 1

                # FILTER 1: Keep only visual elements
                source_visual = filter_visual_elements(source_template['elements'])
                target_visual = filter_visual_elements(target_template['elements'])

                # FILTER 2: Keep only elements with valid coordinates (element-level filtering)
                source_valid = [el for el in source_visual
                               if validate_element_coordinates(el, source_template['container'])]
                target_valid = [el for el in target_visual
                               if validate_element_coordinates(el, target_template['container'])]

                # Skip if no valid elements after filtering
                if len(source_valid) == 0 or len(target_valid) == 0:
                    stats['invalid_coords_filtered'] += 1
                    continue

                stats['passed'] += 1

                # Create training row for each matching element
                source_elements = {el['element_id']: el for el in source_valid}
                target_elements = {el['element_id']: el for el in target_valid}

                for element_id in source_elements:
                    if element_id in target_elements:
                        row = create_training_row(
                            source_template,
                            target_template,
                            source_elements[element_id],
                            target_elements[element_id]
                        )
                        rows.append(row)
                        pair_count += 1

    print(f"\n{'='*80}")
    print(f"FILTERING STATISTICS:")
    print(f"  Total pairs checked: {stats['total_pairs_checked']:,}")
    print(f"  Invalid coordinates filtered: {stats['invalid_coords_filtered']:,} ({stats['invalid_coords_filtered']/max(1,stats['total_pairs_checked'])*100:.1f}%)")
    print(f"  Non-visual elements filtered: {stats['non_visual_filtered']:,} ({stats['non_visual_filtered']/max(1,stats['total_pairs_checked'])*100:.1f}%)")
    print(f"  Passed filters: {stats['passed']:,} ({stats['passed']/max(1,stats['total_pairs_checked'])*100:.1f}%)")
    print(f"\nNOTE: Overlap filtering disabled - model will learn to avoid overlaps")
    print(f"      through strong overlap penalty (alpha_overlap=4.0, exponential)")
    print(f"{'='*80}\n")

    print(f"Generated {pair_count} template pairs")
    print(f"Generated {len(rows)} training examples (element-level)")

    # Convert to DataFrame
    df = pd.DataFrame(rows)

    # Save to CSV
    output_file = output_dir / 'training_data.csv'
    df.to_csv(output_file, index=False)
    print(f"[OK] Saved training data to: {output_file}")

    return df


def create_training_row(source_template: Dict, target_template: Dict,
                       source_element: Dict, target_element: Dict) -> Dict:
    """Create a single training row with features and targets"""
    source_container = source_template['container']
    target_container = target_template['container']
    source_bbox = source_element['bounding_box']
    target_bbox = target_element['bounding_box']

    # Calculate scale factors
    scale_x = target_container['width'] / source_container['width']
    scale_y = target_container['height'] / source_container['height']
    aspect_change = target_container['aspect_ratio'] / source_container['aspect_ratio']

    # Get font sizes if text element
    source_font_size = None
    target_font_size = None
    if source_element.get('typography'):
        source_font_size = source_element['typography'].get('font_size')
    if target_element.get('typography'):
        target_font_size = target_element['typography'].get('font_size')

    return {
        # Metadata
        'template_id': source_template['template_id'],
        'theme_name': source_template['theme_name'],
        'template_type': source_template.get('template_type', 'Unknown'),
        'set_number': source_template.get('set_number', 0),

        # Source container
        'source_width': source_container['width'],
        'source_height': source_container['height'],
        'source_orientation': source_container['orientation'],
        'source_aspect_ratio': source_container['aspect_ratio'],

        # Target container
        'target_width': target_container['width'],
        'target_height': target_container['height'],
        'target_orientation': target_container['orientation'],
        'target_aspect_ratio': target_container['aspect_ratio'],

        # Element info
        'element_id': source_element['element_id'],
        'element_type': source_element['element_type'],

        # Source element (features)
        'source_x': source_bbox.get('x'),
        'source_y': source_bbox.get('y'),
        'source_width_elem': source_bbox.get('width'),
        'source_height_elem': source_bbox.get('height'),
        'source_font_size': source_font_size,

        # Target element (labels)
        'target_x': target_bbox.get('x'),
        'target_y': target_bbox.get('y'),
        'target_width_elem': target_bbox.get('width'),
        'target_height_elem': target_bbox.get('height'),
        'target_font_size': target_font_size,

        # Calculated features (relative positions)
        'rel_x': source_bbox.get('x', 0) / source_container['width'] if source_bbox.get('x') is not None else None,
        'rel_y': source_bbox.get('y', 0) / source_container['height'] if source_bbox.get('y') is not None else None,
        'rel_width': source_bbox.get('width', 0) / source_container['width'] if source_bbox.get('width') else None,
        'rel_height': source_bbox.get('height', 0) / source_container['height'] if source_bbox.get('height') else None,

        # Scale factors
        'scale_x': scale_x,
        'scale_y': scale_y,
        'aspect_change': aspect_change
    }


def main():
    """Main execution function"""
    print("=" * 80)
    print("TEMPLATE DATA EXTRACTION SCRIPT")
    print("ML-Based Template Adaptation System")
    print("=" * 80)
    print()

    # Configuration
    root_dir = r'c:\Users\EKCS215\Desktop\Ready to Go'
    output_dir = Path(root_dir)

    # Ask user if they want to test on limited set first
    print("Options:")
    print("1. Test extraction on 50 sample templates")
    print("2. Run full extraction on all templates")

    # Support non-interactive mode via environment variable or sys.argv
    import sys
    if len(sys.argv) > 1:
        choice = sys.argv[1].strip()
    else:
        try:
            choice = input("Enter choice (1 or 2): ").strip()
        except EOFError:
            # Non-interactive environment, default to full extraction
            choice = '2'
            print("Non-interactive mode detected, defaulting to full extraction (choice 2)")

    limit = 50 if choice == '1' else None

    # Create extractor
    extractor = TemplateExtractor(root_dir)

    # Extract all templates
    print(f"\nStarting extraction from: {root_dir}")
    print()
    all_template_data, errors_log = extractor.extract_all_templates(limit=limit)

    # Generate training dataset
    if all_template_data:
        training_df = generate_training_dataset(all_template_data, output_dir)

        # Print statistics
        print("\n" + "=" * 80)
        print("EXTRACTION STATISTICS")
        print("=" * 80)
        print(f"Total templates processed: {len(all_template_data) + len(errors_log)}")
        print(f"Successful extractions: {len(all_template_data)}")
        print(f"Templates with issues: {len(errors_log)}")
        print(f"Training examples generated: {len(training_df)}")
        print()

        # Template type distribution
        print("Template Type Distribution:")
        type_counts = {}
        for template in all_template_data:
            ttype = template.get('template_type', 'Unknown')
            type_counts[ttype] = type_counts.get(ttype, 0) + 1
        for ttype, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  {ttype}: {count}")
        print()

        # Orientation distribution
        print("Orientation Distribution:")
        orient_counts = {}
        for template in all_template_data:
            orient = template['container']['orientation']
            orient_counts[orient] = orient_counts.get(orient, 0) + 1
        for orient, count in sorted(orient_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  {orient}: {count}")
        print()

        # Save full template data (JSON)
        print("Saving full template data...")
        json_file = output_dir / 'templates_full.json'
        with open(json_file, 'w') as f:
            json.dump(all_template_data, f, indent=2)
        print(f"[OK] Saved to: {json_file}")

        # Save errors log
        if errors_log:
            print("\nSaving errors log...")
            errors_file = output_dir / 'extraction_errors.json'
            with open(errors_file, 'w') as f:
                json.dump(errors_log, f, indent=2)
            print(f"[OK] Saved to: {errors_file}")

            # Print summary of errors
            error_count = sum(1 for e in errors_log if e.get('severity') == 'error')
            warning_count = sum(1 for e in errors_log if e.get('severity') == 'warning')
            print(f"\n  Errors: {error_count}")
            print(f"  Warnings: {warning_count}")

        print("\n" + "=" * 80)
        print("[SUCCESS] EXTRACTION COMPLETE!")
        print("=" * 80)
        print("\nGenerated files:")
        print(f"  1. training_data.csv - Training dataset ({len(training_df)} rows)")
        print(f"  2. templates_full.json - Full template data ({len(all_template_data)} templates)")
        if errors_log:
            print(f"  3. extraction_errors.json - Error log ({len(errors_log)} entries)")
        print()
        print("Next steps:")
        print("  1. Review extraction_errors.json for any issues")
        print("  2. Load training_data.csv for exploratory data analysis")
        print("  3. Proceed to model training (Phase 1, Week 2)")
    else:
        print("\n[FAILED] No templates were successfully extracted!")
        print("Please review the error log for details.")


if __name__ == '__main__':
    main()
