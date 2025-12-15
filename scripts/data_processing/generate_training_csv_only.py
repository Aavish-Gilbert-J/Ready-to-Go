"""
Quick script to generate training CSV from existing templates_full.json
Skips re-extraction since templates_full.json already exists.
"""

import json
import pandas as pd
from pathlib import Path
from typing import List, Dict
import sys

# Add parent directory to path to import from extract_template_data
sys.path.insert(0, str(Path(__file__).parent))
from extract_template_data import generate_training_dataset

def main():
    root_dir = r'c:\Users\EKCS215\Desktop\Ready to Go'
    templates_file = Path(root_dir) / 'templates_full.json'

    print("=" * 80)
    print("GENERATE TRAINING CSV FROM EXISTING TEMPLATES")
    print("=" * 80)
    print(f"\nLoading templates from: {templates_file}")

    # Load existing templates
    with open(templates_file, 'r', encoding='utf-8') as f:
        all_template_data = json.load(f)

    print(f"Loaded {len(all_template_data)} templates")
    print(f"\nGenerating training dataset with quality filtering...")
    print("  - Overlap threshold: 20% IoU")
    print("  - Visual elements only: image, logo, text, heading, subheading, cta, button, etc.")
    print()

    # Generate training dataset
    training_df = generate_training_dataset(all_template_data, Path(root_dir))

    print(f"\n✓ Training dataset generated!")
    print(f"  Total rows: {len(training_df):,}")
    print(f"  Saved to: {root_dir}/training_data.csv")

    # Show sample
    print(f"\nSample rows:")
    print(training_df.head(3))

    return training_df

if __name__ == "__main__":
    main()
