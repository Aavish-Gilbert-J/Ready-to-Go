"""
Non-interactive wrapper to run full extraction
"""
from pathlib import Path
from extract_template_data import TemplateExtractor, generate_training_dataset
import json

# Configuration
root_dir = r'c:\Users\EKCS215\Desktop\Ready to Go'
output_dir = Path(root_dir)

print("=" * 80)
print("TEMPLATE DATA EXTRACTION SCRIPT")
print("ML-Based Template Adaptation System")
print("=" * 80)
print()
print("Running FULL extraction on all templates...")
print()

# Create extractor
extractor = TemplateExtractor(root_dir)

# Extract all templates (no limit = full extraction)
print(f"Starting extraction from: {root_dir}")
print()
all_template_data, errors_log = extractor.extract_all_templates(limit=None)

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
