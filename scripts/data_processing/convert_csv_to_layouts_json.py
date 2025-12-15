"""
Convert training_data.csv to layouts.json format for LayoutDataset
"""

import pandas as pd
import json
from pathlib import Path
from collections import defaultdict

def main():
    root_dir = Path(r'c:\Users\EKCS215\Desktop\Ready to Go')
    csv_path = root_dir / 'training_data.csv'
    output_path = root_dir / 'neural_models' / 'data' / 'processed' / 'layouts.json'

    print("=" * 80)
    print("CONVERTING CSV TO LAYOUTS JSON")
    print("=" * 80)
    print(f"\nReading: {csv_path}")

    # Load CSV
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} rows")

    # Convert each row to a layout (each row is a single element in a template pair)
    layouts = []
    grouped = df.groupby('template_id')

    print(f"\nConverting {len(grouped)} unique template sources...")

    layout_id_counter = 0
    for template_id, group in grouped:
        layout_id_counter += 1
        # Get first row for container/transform info
        first_row = group.iloc[0]

        # Source container
        source_container = {
            'width': float(first_row['source_width']),
            'height': float(first_row['source_height']),
            'aspect_ratio': float(first_row['source_aspect_ratio']),
            'orientation': first_row['source_orientation']
        }

        # Target container
        target_container = {
            'width': float(first_row['target_width']),
            'height': float(first_row['target_height']),
            'aspect_ratio': float(first_row['target_aspect_ratio']),
            'orientation': first_row['target_orientation']
        }

        # Transform features
        transform_features = {
            'scale_x': float(first_row['scale_x']),
            'scale_y': float(first_row['scale_y']),
            'aspect_change': float(first_row['aspect_change'])
        }

        # Elements
        elements = []
        for _, row in group.iterrows():
            element = {
                'element_id': row['element_id'],
                'element_type': row['element_type'],
                # LayoutDataset expects bboxes as lists [x, y, w, h], not dicts
                'source_bbox': [
                    float(row['source_x']),
                    float(row['source_y']),
                    float(row['source_width_elem']),
                    float(row['source_height_elem'])
                ],
                'target_bbox': [
                    float(row['target_x']),
                    float(row['target_y']),
                    float(row['target_width_elem']),
                    float(row['target_height_elem'])
                ],
                # rel_position expects list [rel_x, rel_y, rel_w, rel_h]
                'rel_position': [
                    float(row['rel_x']) if pd.notna(row['rel_x']) else None,
                    float(row['rel_y']) if pd.notna(row['rel_y']) else None,
                    float(row['rel_width']) if pd.notna(row['rel_width']) else None,
                    float(row['rel_height']) if pd.notna(row['rel_height']) else None
                ],
                'has_absolute_coords': True  # All our CSV data has absolute coordinates
            }
            elements.append(element)

        layout = {
            'layout_id': f"layout_{layout_id_counter:05d}",  # Unique layout ID
            'source_template_id': template_id,
            'target_template_id': f"{template_id}_target",  # Dummy target ID
            'source_container': source_container,
            'target_container': target_container,
            'transform_features': transform_features,
            'elements': elements
        }
        layouts.append(layout)

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save as JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(layouts, f, indent=2)

    print(f"\n✓ Saved {len(layouts):,} layouts to: {output_path}")
    print(f"\nDataset statistics:")
    print(f"  Template pairs: {len(layouts):,}")
    print(f"  Total elements: {len(df):,}")
    print(f"  Avg elements per layout: {len(df) / len(layouts):.1f}")

if __name__ == "__main__":
    main()
