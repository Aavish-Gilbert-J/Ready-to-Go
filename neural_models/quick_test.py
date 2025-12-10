"""Quick test to verify NaN fixes"""
import torch
import yaml
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from models.layout_transformer import LayoutTransformer
from training.loss_functions import LayoutAdaptationLoss
from data.layout_dataset import create_dataloaders

# Load configs
with open('configs/model_config.yaml', 'r') as f:
    full_config = yaml.safe_load(f)
model_config = full_config['model']

# Create model
device = torch.device('cuda')
model = LayoutTransformer(
    d_model=model_config['d_model'],
    n_heads=model_config['n_heads'],
    n_encoder_layers=model_config['n_encoder_layers'],
    n_decoder_layers=model_config['n_decoder_layers'],
    d_ff=model_config['d_ff'],
    n_element_types=5,
    dropout=model_config['dropout'],
    max_seq_length=model_config['max_seq_length'],
    use_gradient_checkpointing=False
).to(device)

# Load data
layouts_path = Path('data/processed/layouts.json')
train_loader, _, _ = create_dataloaders(layouts_path=str(layouts_path), batch_size=8, num_workers=0)

# Create loss
criterion = LayoutAdaptationLoss(
    alpha_position=1.0,
    alpha_size=0.5,
    alpha_overlap=2.0,
    alpha_boundary=1.5,
    alpha_aspect=0.5
)

# Test 10 batches
print('Testing 10 batches for NaN/Inf...')
nan_count = 0
for i, batch in enumerate(train_loader):
    if i >= 10:
        break

    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    model.eval()
    with torch.no_grad():
        pred_pos, pred_sizes = model(
            source_containers=batch['source_containers'],
            source_element_types=batch['element_types'],
            source_bboxes=batch['source_bboxes'],
            source_rel_positions=batch['rel_positions'],
            target_containers=batch['target_containers'],
            transform_features=batch['transform_features'],
            src_padding_mask=batch['padding_mask'],
            tgt_padding_mask=batch['padding_mask']
        )

        loss, _ = criterion(
            pred_pos,
            pred_sizes,
            batch['target_bboxes'],
            batch['target_containers'],
            batch['padding_mask']
        )

        if torch.isnan(loss) or torch.isinf(loss):
            print(f'  Batch {i}: LOSS = {loss.item()} [FAIL]')
            nan_count += 1
        else:
            print(f'  Batch {i}: Loss = {loss.item():.6f} [OK]')

print(f'\nResult: {nan_count}/10 batches had NaN/Inf')
if nan_count == 0:
    print('[SUCCESS] All batches produced valid losses!')
    print('Ready to resume training!')
else:
    print(f'[WARNING] Still have {nan_count} batches with NaN/Inf')
