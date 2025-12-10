"""
Diagnostic script to identify source of NaN/inf losses
"""

import torch
import yaml
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from models.layout_transformer import LayoutTransformer
from training.loss_functions import LayoutAdaptationLoss
from data.layout_dataset import create_dataloaders

def check_tensor(tensor, name):
    """Check tensor for NaN/inf and print stats."""
    has_nan = torch.isnan(tensor).any()
    has_inf = torch.isinf(tensor).any()
    print(f"\n{name}:")
    print(f"  Shape: {tensor.shape}")
    print(f"  Has NaN: {has_nan}")
    print(f"  Has Inf: {has_inf}")
    print(f"  Min: {tensor.min().item():.6f}")
    print(f"  Max: {tensor.max().item():.6f}")
    print(f"  Mean: {tensor.mean().item():.6f}")
    print(f"  Std: {tensor.std().item():.6f}")
    return has_nan or has_inf

def main():
    print("="*80)
    print("NaN/Inf Diagnostic Script")
    print("="*80)

    # Load configs
    config_path = Path(__file__).parent / "configs" / "training_config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    model_config_path = Path(__file__).parent / "configs" / "model_config.yaml"
    with open(model_config_path, 'r') as f:
        full_config = yaml.safe_load(f)

    model_config = full_config['model']
    element_types = full_config['element_types']

    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    model = LayoutTransformer(
        d_model=model_config['d_model'],
        n_heads=model_config['n_heads'],
        n_encoder_layers=model_config['n_encoder_layers'],
        n_decoder_layers=model_config['n_decoder_layers'],
        d_ff=model_config['d_ff'],
        n_element_types=len(element_types),
        dropout=model_config['dropout'],
        max_seq_length=model_config['max_seq_length'],
        use_gradient_checkpointing=False  # Disable for debugging
    ).to(device)

    # Create loss function
    loss_weights = config['loss_weights']
    criterion = LayoutAdaptationLoss(
        alpha_position=loss_weights['alpha_position'],
        alpha_size=loss_weights['alpha_size'],
        alpha_overlap=loss_weights['alpha_overlap'],
        alpha_boundary=loss_weights['alpha_boundary'],
        alpha_aspect=loss_weights['alpha_aspect']
    )

    # Load data
    layouts_path = Path(__file__).parent / "data" / "processed" / "layouts.json"
    train_loader, val_loader, test_loader = create_dataloaders(
        layouts_path=str(layouts_path),
        batch_size=config['training']['batch_size'],
        num_workers=0  # Disable multiprocessing for debugging
    )

    # Get first batch
    print("\n" + "="*80)
    print("Analyzing First Batch")
    print("="*80)

    batch = next(iter(train_loader))
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}

    # Check input data
    print("\n[1] INPUT DATA CHECK")
    has_nan = False
    has_nan |= check_tensor(batch['source_containers'], "source_containers")
    has_nan |= check_tensor(batch['target_containers'], "target_containers")
    has_nan |= check_tensor(batch['transform_features'], "transform_features")
    has_nan |= check_tensor(batch['source_bboxes'], "source_bboxes")
    has_nan |= check_tensor(batch['target_bboxes'], "target_bboxes")
    has_nan |= check_tensor(batch['rel_positions'], "rel_positions")

    if has_nan:
        print("\n⚠️ WARNING: Input data contains NaN/Inf!")
        return
    else:
        print("\n✓ Input data is clean (no NaN/Inf)")

    # Forward pass
    print("\n[2] MODEL FORWARD PASS CHECK")
    model.eval()
    with torch.no_grad():
        try:
            pred_positions, pred_sizes = model(
                source_containers=batch['source_containers'],
                source_element_types=batch['element_types'],
                source_bboxes=batch['source_bboxes'],
                source_rel_positions=batch['rel_positions'],
                target_containers=batch['target_containers'],
                transform_features=batch['transform_features'],
                src_padding_mask=batch['padding_mask'],
                tgt_padding_mask=batch['padding_mask']
            )

            has_nan = False
            has_nan |= check_tensor(pred_positions, "pred_positions")
            has_nan |= check_tensor(pred_sizes, "pred_sizes")

            if has_nan:
                print("\n⚠️ WARNING: Model outputs contain NaN/Inf!")
                print("  → Problem is in model architecture or weights")
                return
            else:
                print("\n✓ Model outputs are clean (no NaN/Inf)")

        except Exception as e:
            print(f"\n❌ ERROR in forward pass: {e}")
            return

    # Loss computation
    print("\n[3] LOSS COMPUTATION CHECK")

    try:
        loss, loss_dict = criterion(
            pred_positions=pred_positions,
            pred_sizes=pred_sizes,
            target_bboxes=batch['target_bboxes'],
            target_containers=batch['target_containers'],
            padding_mask=batch['padding_mask']
        )

        print(f"\nLoss components:")
        for key, value in loss_dict.items():
            if isinstance(value, torch.Tensor):
                is_nan = torch.isnan(value).any()
                is_inf = torch.isinf(value).any()
                print(f"  {key}: {value.item():.6f} (NaN={is_nan}, Inf={is_inf})")

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\n⚠️ WARNING: Total loss is {loss.item()}!")
            print("  → Problem is in loss computation")
        else:
            print(f"\n✓ Loss is clean: {loss.item():.6f}")

    except Exception as e:
        print(f"\n❌ ERROR in loss computation: {e}")
        import traceback
        traceback.print_exc()
        return

    # Training mode test
    print("\n[4] TRAINING MODE CHECK (WITH GRADIENTS)")
    model.train()

    try:
        # Forward with gradients
        pred_positions, pred_sizes = model(
            source_containers=batch['source_containers'],
            source_element_types=batch['element_types'],
            source_bboxes=batch['source_bboxes'],
            source_rel_positions=batch['rel_positions'],
            target_containers=batch['target_containers'],
            transform_features=batch['transform_features'],
            src_padding_mask=batch['padding_mask'],
            tgt_padding_mask=batch['padding_mask']
        )

        loss, loss_dict = criterion(
            pred_positions=pred_positions,
            pred_sizes=pred_sizes,
            target_bboxes=batch['target_bboxes'],
            target_containers=batch['target_containers'],
            padding_mask=batch['padding_mask']
        )

        print(f"\nTraining mode loss: {loss.item():.6f}")

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"⚠️ WARNING: Loss is {loss.item()} in training mode!")
        else:
            print("✓ Loss is clean in training mode")

            # Test backward pass
            print("\n[5] BACKWARD PASS CHECK")
            optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
            optimizer.zero_grad()
            loss.backward()

            # Check gradients
            has_nan_grad = False
            max_grad = 0.0
            for name, param in model.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        print(f"  ⚠️ NaN/Inf gradient in {name}")
                        has_nan_grad = True
                    max_grad = max(max_grad, param.grad.abs().max().item())

            if has_nan_grad:
                print("\n⚠️ WARNING: Gradients contain NaN/Inf!")
            else:
                print(f"\n✓ Gradients are clean (max grad: {max_grad:.6f})")

    except Exception as e:
        print(f"\n❌ ERROR in training mode: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n" + "="*80)
    print("DIAGNOSTIC COMPLETE")
    print("="*80)

    # Test multiple batches
    print("\n[6] TESTING MULTIPLE BATCHES")
    nan_count = 0
    total_batches = min(10, len(train_loader))

    for i, batch in enumerate(train_loader):
        if i >= total_batches:
            break

        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()}

        model.eval()
        with torch.no_grad():
            pred_positions, pred_sizes = model(
                source_containers=batch['source_containers'],
                source_element_types=batch['element_types'],
                source_bboxes=batch['source_bboxes'],
                source_rel_positions=batch['rel_positions'],
                target_containers=batch['target_containers'],
                transform_features=batch['transform_features'],
                src_padding_mask=batch['padding_mask'],
                tgt_padding_mask=batch['padding_mask']
            )

            loss, loss_dict = criterion(
                pred_positions=pred_positions,
                pred_sizes=pred_sizes,
                target_bboxes=batch['target_bboxes'],
                target_containers=batch['target_containers'],
                padding_mask=batch['padding_mask']
            )

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  Batch {i}: LOSS = {loss.item()} ❌")
                nan_count += 1
            else:
                print(f"  Batch {i}: Loss = {loss.item():.6f} ✓")

    print(f"\nSummary: {nan_count}/{total_batches} batches had NaN/Inf loss")

    if nan_count == total_batches:
        print("\n⚠️ ALL BATCHES FAIL - Problem is systematic!")
        print("  Likely causes:")
        print("  1. Model initialization issue")
        print("  2. Loss function always produces NaN/Inf")
        print("  3. Data preprocessing issue")
    elif nan_count > 0:
        print(f"\n⚠️ {nan_count} batches fail - Problem is batch-specific!")
        print("  Likely causes:")
        print("  1. Some data samples have edge cases")
        print("  2. Padding mask issue")
        print("  3. Specific layout patterns trigger instability")

if __name__ == "__main__":
    main()
