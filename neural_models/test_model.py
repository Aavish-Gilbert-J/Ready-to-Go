"""
Test LayoutTransformer Forward Pass
Verifies architecture works correctly and checks VRAM usage on RTX 3050
"""

import torch
import yaml
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from models.layout_transformer import LayoutTransformer, count_parameters

def create_dummy_batch(batch_size=4, seq_len=10):
    """Create dummy batch matching expected input format."""
    return {
        'source_containers': torch.rand(batch_size, 4),
        'target_containers': torch.rand(batch_size, 4),
        'transform_features': torch.rand(batch_size, 3),
        'element_types': torch.randint(0, 5, (batch_size, seq_len)),
        'source_bboxes': torch.rand(batch_size, seq_len, 4),
        'target_bboxes': torch.rand(batch_size, seq_len, 4),
        'rel_positions': torch.rand(batch_size, seq_len, 4),
        'padding_mask': torch.ones(batch_size, seq_len, dtype=torch.bool)
    }


def test_model_forward_pass():
    """Test model forward pass and measure VRAM usage."""
    print("=" * 80)
    print("Testing LayoutTransformer on RTX 3050")
    print("=" * 80)

    # Load configs
    config_path = Path(__file__).parent / "configs" / "model_config.yaml"
    with open(config_path, 'r') as f:
        full_config = yaml.safe_load(f)

    model_config = full_config['model']
    element_types = full_config['element_types']
    checkpointing = full_config['checkpointing']

    # Check CUDA availability
    if not torch.cuda.is_available():
        print("\n[WARNING]  WARNING: CUDA not available. Testing on CPU.")
        device = torch.device('cpu')
    else:
        device = torch.device('cuda')
        print(f"\n[OK] GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"  Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Create model
    print("\n" + "=" * 80)
    print("Creating LayoutTransformer...")
    print("=" * 80)

    model = LayoutTransformer(
        d_model=model_config['d_model'],
        n_heads=model_config['n_heads'],
        n_encoder_layers=model_config['n_encoder_layers'],
        n_decoder_layers=model_config['n_decoder_layers'],
        d_ff=model_config['d_ff'],
        n_element_types=len(element_types),
        dropout=model_config['dropout'],
        max_seq_length=model_config['max_seq_length'],
        use_gradient_checkpointing=checkpointing['gradient_checkpointing']
    ).to(device)

    print(f"\n[OK] Model created successfully")
    print(f"  Total parameters: {count_parameters(model):,}")
    print(f"  Estimated size (FP32): {count_parameters(model) * 4 / 1024**2:.1f} MB")
    print(f"  Estimated size (FP16): {count_parameters(model) * 2 / 1024**2:.1f} MB")

    if device.type == 'cuda':
        print(f"\n  VRAM after model load: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    # Create dummy batch
    print("\n" + "=" * 80)
    print("Testing forward pass...")
    print("=" * 80)

    batch_size = 8  # Same as training config
    seq_len = 12    # Typical layout size

    batch = create_dummy_batch(batch_size, seq_len)

    # Move batch to device
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
             for k, v in batch.items()}

    print(f"\nInput shapes:")
    print(f"  source_containers: {batch['source_containers'].shape}")
    print(f"  element_types: {batch['element_types'].shape}")
    print(f"  source_bboxes: {batch['source_bboxes'].shape}")
    print(f"  target_bboxes: {batch['target_bboxes'].shape}")

    # Forward pass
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

        print(f"\n[OK] Forward pass successful!")
        print(f"\nOutput shapes:")
        print(f"  Predicted positions: {pred_positions.shape}")
        print(f"  Predicted sizes: {pred_sizes.shape}")

        # Verify shapes
        assert pred_positions.shape == (batch_size, seq_len, 2), \
            f"Expected positions shape ({batch_size}, {seq_len}, 2), got {pred_positions.shape}"
        assert pred_sizes.shape == (batch_size, seq_len, 2), \
            f"Expected sizes shape ({batch_size}, {seq_len}, 2), got {pred_sizes.shape}"

        # Verify outputs are in [0, 1] range (sigmoid applied)
        assert (pred_positions >= 0).all() and (pred_positions <= 1).all(), \
            "Positions not in [0, 1] range"
        assert (pred_sizes >= 0).all() and (pred_sizes <= 1).all(), \
            "Sizes not in [0, 1] range"

        print(f"\n[OK] Output shapes correct")
        print(f"[OK] Outputs in [0, 1] range (sigmoid working)")

        if device.type == 'cuda':
            print(f"\n  VRAM after forward pass: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            print(f"  Peak VRAM usage: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

    except Exception as e:
        print(f"\n[ERROR] Forward pass failed: {e}")
        raise

    # Test backward pass (training simulation)
    print("\n" + "=" * 80)
    print("Testing backward pass (training simulation)...")
    print("=" * 80)

    try:
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        # Forward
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

        # Simple MSE loss for testing
        loss = torch.nn.functional.mse_loss(pred_positions, batch['target_bboxes'][:, :, :2])

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"\n[OK] Backward pass successful!")
        print(f"  Loss: {loss.item():.4f}")

        if device.type == 'cuda':
            print(f"\n  VRAM after backward pass: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            print(f"  Peak VRAM usage: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

            # Check if within 8GB limit
            peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3
            if peak_vram_gb < 7.5:
                print(f"\n[OK] VRAM usage ({peak_vram_gb:.2f} GB) is safe for RTX 3050 (8GB)")
            else:
                print(f"\n[WARNING]  WARNING: VRAM usage ({peak_vram_gb:.2f} GB) may be too high for RTX 3050")

    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"\n[ERROR] Out of memory error!")
            print(f"  Reduce batch_size or model dimensions in config")
            if device.type == 'cuda':
                print(f"  Peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
        else:
            print(f"\n[ERROR] Backward pass failed: {e}")
        raise

    # Test mixed precision (FP16)
    print("\n" + "=" * 80)
    print("Testing mixed precision (FP16)...")
    print("=" * 80)

    try:
        from torch.cuda.amp import autocast, GradScaler

        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            scaler = GradScaler()

            with autocast():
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

                loss = torch.nn.functional.mse_loss(pred_positions, batch['target_bboxes'][:, :, :2])

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            print(f"\n[OK] Mixed precision (FP16) working!")
            print(f"  Peak VRAM with FP16: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
            print(f"  Expected ~50% memory savings vs FP32")
        else:
            print("\n[WARNING]  Skipping FP16 test (CPU mode)")

    except Exception as e:
        print(f"\n[ERROR] Mixed precision test failed: {e}")
        raise

    print("\n" + "=" * 80)
    print("[OK] ALL TESTS PASSED!")
    print("=" * 80)
    print("\nModel is ready for training.")
    print("Next step: Fix preprocessing and start Phase 1 training")


if __name__ == "__main__":
    test_model_forward_pass()
