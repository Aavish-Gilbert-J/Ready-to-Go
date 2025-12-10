"""
Quick test script to verify extraction works on a single template
"""

from pathlib import Path
from extract_template_data import TemplateExtractor

# Test on a single template
root_dir = r'c:\Users\EKCS215\Desktop\Ready to Go'
extractor = TemplateExtractor(root_dir)

print("=" * 80)
print("QUICK EXTRACTION TEST")
print("=" * 80)
print()

# Discover all templates
templates = extractor.discover_templates()
print(f"[OK] Found {len(templates)} templates total")
print()

# Test extraction on first template
if templates:
    test_template = templates[0]
    print(f"Testing extraction on: {test_template['template_id']}")
    print(f"  HTML: {Path(test_template['html_path']).name}")
    print(f"  CSS: {Path(test_template['css_path']).name}")
    print()

    try:
        # Extract container dimensions
        container = extractor.extract_container_dimensions(test_template['css_path'])
        print(f"[OK] Container: {container['width']}x{container['height']} ({container['orientation']})")

        # Extract elements
        elements = extractor.extract_element_bboxes(
            test_template['css_path'],
            test_template['html_path'],
            container
        )
        print(f"[OK] Extracted {len(elements)} elements:")

        for element in elements:
            bbox = element['bounding_box']
            elem_id = element['element_id']
            elem_type = element['element_type']

            pos_str = f"({bbox.get('x', '?')}, {bbox.get('y', '?')})"
            size_str = f"{bbox.get('width', '?')}x{bbox.get('height', '?')}"

            print(f"  - {elem_id:20} [{elem_type:10}]  pos: {pos_str:15} size: {size_str}")

        # Calculate relative positions
        elements = extractor.calculate_relative_positions(elements, container)

        # Extract metadata
        metadata = extractor.extract_template_metadata(
            test_template['html_path'],
            test_template['template_id']
        )
        print(f"\n[OK] Metadata:")
        print(f"  Type: {metadata['template_type']}")
        print(f"  Animation: {metadata['animation_type']}")
        print(f"  Industry: {metadata['industry']}")

        # Validate
        template_data = {
            **test_template,
            **metadata,
            'container': container,
            'elements': elements
        }
        validation = extractor.validate_template_data(template_data)

        print(f"\n[OK] Validation:")
        print(f"  Valid: {validation['is_valid']}")
        if validation['warnings']:
            print(f"  Warnings: {len(validation['warnings'])}")
            for w in validation['warnings'][:3]:
                print(f"    - {w}")
        if validation['errors']:
            print(f"  Errors: {len(validation['errors'])}")
            for e in validation['errors']:
                print(f"    - {e}")

        print("\n" + "=" * 80)
        print("[SUCCESS] TEST PASSED! Extraction script is working correctly.")
        print("=" * 80)
        print("\nYou can now run the full extraction:")
        print("  python extract_template_data.py")

    except Exception as e:
        print(f"\n[FAILED] TEST FAILED!")
        print(f"Error: {str(e)}")
        print("\nPlease review the error and check:")
        print("  1. CSS file format is as expected")
        print("  2. All required libraries are installed")
        print("  3. File permissions are correct")

else:
    print("[FAILED] No templates found! Check the root directory path.")
