"""
Training Script for LayoutTransformer
Optimized for RTX 3050 (8GB VRAM) with mixed precision training
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
import yaml
import logging
import time
from pathlib import Path
from typing import Dict
import sys
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.layout_transformer import LayoutTransformer, count_parameters
from training.loss_functions import LayoutAdaptationLoss
from evaluation.metrics import LayoutMetrics, print_metrics
from data.layout_dataset import create_dataloaders

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LayoutTrainer:
    """Trainer for LayoutTransformer with RTX 3050 optimizations."""

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        test_loader,
        config: Dict,
        device: torch.device,
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "logs"
    ):
        """
        Initialize trainer.

        Args:
            model: LayoutTransformer model
            train_loader: Training dataloader
            val_loader: Validation dataloader
            test_loader: Test dataloader
            config: Training configuration
            device: torch device
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory for TensorBoard logs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.device = device

        # Directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Loss function
        loss_weights = config['loss_weights']
        self.criterion = LayoutAdaptationLoss(
            alpha_position=loss_weights['alpha_position'],
            alpha_size=loss_weights['alpha_size'],
            alpha_overlap=loss_weights['alpha_overlap'],
            alpha_boundary=loss_weights['alpha_boundary'],
            alpha_aspect=loss_weights['alpha_aspect']
        )

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['optimizer']['learning_rate'],
            betas=config['optimizer']['betas'],
            eps=config['optimizer']['eps'],
            weight_decay=config['optimizer']['weight_decay']
        )

        # Learning rate scheduler (warmup + decay)
        self.scheduler = self._create_scheduler()

        # Mixed precision scaler (for FP16)
        self.use_amp = config['mixed_precision']['enabled']
        self.scaler = GradScaler() if self.use_amp else None

        # Gradient accumulation
        self.accumulation_steps = config['training']['gradient_accumulation_steps']

        # Early stopping
        self.early_stopping_patience = config['early_stopping']['patience']
        self.best_val_loss = float('inf')
        self.patience_counter = 0

        # TensorBoard
        self.writer = SummaryWriter(log_dir=self.log_dir)

        # Training state
        self.global_step = 0
        self.epoch = 0

        logger.info("Trainer initialized")
        logger.info(f"  Device: {device}")
        logger.info(f"  Model parameters: {count_parameters(self.model):,}")
        logger.info(f"  Mixed precision (FP16): {self.use_amp}")
        logger.info(f"  Gradient accumulation steps: {self.accumulation_steps}")
        logger.info(f"  Effective batch size: {config['training']['batch_size'] * self.accumulation_steps}")

    def _create_scheduler(self):
        """Create learning rate scheduler with warmup."""
        warmup_steps = self.config['lr_scheduler']['warmup_steps']
        total_steps = len(self.train_loader) * self.config['training']['max_epochs']

        def lr_lambda(step):
            if step < warmup_steps:
                # Linear warmup
                return float(step) / float(max(1, warmup_steps))
            else:
                # Cosine decay
                progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159))))

        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0.0
        epoch_metrics = {
            'position_loss': 0.0,
            'size_loss': 0.0,
            'overlap_penalty': 0.0,
            'boundary_penalty': 0.0,
            'aspect_penalty': 0.0
        }

        num_batches = len(self.train_loader)

        for batch_idx, batch in enumerate(self.train_loader):
            # Move to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            # Forward pass with mixed precision
            with autocast(enabled=self.use_amp):
                pred_positions, pred_sizes = self.model(
                    source_containers=batch['source_containers'],
                    source_element_types=batch['element_types'],
                    source_bboxes=batch['source_bboxes'],
                    source_rel_positions=batch['rel_positions'],
                    target_containers=batch['target_containers'],
                    transform_features=batch['transform_features'],
                    src_padding_mask=batch['padding_mask'],
                    tgt_padding_mask=batch['padding_mask']
                )

                # Compute loss
                loss, loss_dict = self.criterion(
                    pred_positions=pred_positions,
                    pred_sizes=pred_sizes,
                    target_bboxes=batch['target_bboxes'],
                    target_containers=batch['target_containers'],
                    padding_mask=batch['padding_mask']
                )

                # Check for NaN/Inf loss (numerical stability)
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f"  ⚠️ Skipping batch {batch_idx} - loss is {loss.item()}")
                    self.optimizer.zero_grad()  # Clear any accumulated gradients
                    continue

                # Normalize loss by accumulation steps
                loss = loss / self.accumulation_steps

            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Update weights every accumulation_steps
            if (batch_idx + 1) % self.accumulation_steps == 0:
                if self.use_amp:
                    # Unscale gradients and clip
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['gradient_clip']['max_norm']
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['gradient_clip']['max_norm']
                    )
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.scheduler.step()
                self.global_step += 1

                # Log to TensorBoard
                if self.global_step % self.config['logging']['log_every_n_steps'] == 0:
                    self.writer.add_scalar('train/loss', loss_dict['loss'], self.global_step)
                    self.writer.add_scalar('train/lr', self.scheduler.get_last_lr()[0], self.global_step)
                    for key, value in loss_dict.items():
                        if key != 'loss':
                            self.writer.add_scalar(f'train/{key}', value, self.global_step)

            # Accumulate metrics
            epoch_loss += loss_dict['loss']
            for key in epoch_metrics:
                if key in loss_dict:
                    epoch_metrics[key] += loss_dict[key]

            # Log progress
            if (batch_idx + 1) % 100 == 0:
                logger.info(f"  Batch [{batch_idx+1}/{num_batches}] - Loss: {loss_dict['loss']:.4f}")

        # Average metrics
        epoch_loss /= num_batches
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches

        return {'loss': epoch_loss, **epoch_metrics}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate on validation set."""
        self.model.eval()
        val_loss = 0.0
        metrics_computer = LayoutMetrics(denormalize=True)

        for batch in self.val_loader:
            # Move to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            # Forward pass
            pred_positions, pred_sizes = self.model(
                source_containers=batch['source_containers'],
                source_element_types=batch['element_types'],
                source_bboxes=batch['source_bboxes'],
                source_rel_positions=batch['rel_positions'],
                target_containers=batch['target_containers'],
                transform_features=batch['transform_features'],
                src_padding_mask=batch['padding_mask'],
                tgt_padding_mask=batch['padding_mask']
            )

            # Compute loss
            loss, loss_dict = self.criterion(
                pred_positions=pred_positions,
                pred_sizes=pred_sizes,
                target_bboxes=batch['target_bboxes'],
                target_containers=batch['target_containers'],
                padding_mask=batch['padding_mask']
            )

            val_loss += loss_dict['loss']

            # Update metrics
            metrics_computer.update(
                pred_positions=pred_positions,
                pred_sizes=pred_sizes,
                target_bboxes=batch['target_bboxes'],
                target_containers=batch['target_containers'],
                padding_mask=batch['padding_mask']
            )

        # Compute metrics
        metrics = metrics_computer.compute()
        metrics['loss'] = val_loss / len(self.val_loader)

        return metrics

    def train(self):
        """Full training loop with automatic phase transitions."""
        logger.info("="*80)
        logger.info("Starting training")
        logger.info("="*80)

        # Phase tracking
        current_phase = 1
        phase1_epochs = self.config['phases']['phase1']['epochs']
        phase2_epochs = self.config['phases']['phase2']['epochs']

        for epoch in range(self.config['training']['max_epochs']):
            self.epoch = epoch
            epoch_start = time.time()

            # Phase transition logic
            if epoch == phase1_epochs and current_phase == 1:
                logger.info("\n" + "="*80)
                logger.info("PHASE 1 COMPLETED! Transitioning to Phase 2...")
                logger.info("="*80)
                current_phase = 2

                # Update loss weights for Phase 2
                phase2_weights = self.config['phases']['phase2']['loss_weights']
                self.criterion.alpha_overlap = phase2_weights['alpha_overlap']
                self.criterion.alpha_boundary = phase2_weights['alpha_boundary']
                self.criterion.alpha_aspect = phase2_weights['alpha_aspect']

                # Increase learning rate slightly for Phase 2
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = 1e-4

                logger.info(f"  ✓ Enabled overlap penalty: {phase2_weights['alpha_overlap']}")
                logger.info(f"  ✓ Enabled boundary penalty: {phase2_weights['alpha_boundary']}")
                logger.info(f"  ✓ Increased learning rate to 1e-4")
                logger.info("="*80 + "\n")

            phase_name = f"Phase {current_phase}" if current_phase == 1 else f"Phase {current_phase}"
            logger.info(f"\n[{phase_name}] Epoch {epoch+1}/{self.config['training']['max_epochs']}")

            # Train
            train_metrics = self.train_epoch()
            logger.info(f"  Train Loss: {train_metrics['loss']:.4f}")
            logger.info(f"    Position: {train_metrics['position_loss']:.4f}")
            logger.info(f"    Size: {train_metrics['size_loss']:.4f}")
            logger.info(f"    Overlap: {train_metrics['overlap_penalty']:.4f}")
            logger.info(f"    Boundary: {train_metrics['boundary_penalty']:.4f}")

            # Validate
            val_metrics = self.validate()
            logger.info(f"  Val Loss: {val_metrics['loss']:.4f}")
            logger.info(f"  Val R²: {val_metrics['r2_overall']:.4f}")
            logger.info(f"  Val MAE: {val_metrics['mae_overall']:.2f}px")
            logger.info(f"  Val Overlap Rate: {val_metrics['overlap_rate']*100:.2f}%")

            # Log to TensorBoard
            self.writer.add_scalar('val/loss', val_metrics['loss'], epoch)
            self.writer.add_scalar('val/r2', val_metrics['r2_overall'], epoch)
            self.writer.add_scalar('val/mae', val_metrics['mae_overall'], epoch)
            self.writer.add_scalar('val/overlap_rate', val_metrics['overlap_rate'], epoch)

            # Save checkpoint (every epoch for safety)
            self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth', val_metrics)

            # Save best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.patience_counter = 0
                self.save_checkpoint('best_model.pth', val_metrics)
                logger.info(f"  → Saved best model (loss={val_metrics['loss']:.4f})")
            else:
                self.patience_counter += 1

            # Early stopping
            if self.patience_counter >= self.early_stopping_patience:
                logger.info(f"\nEarly stopping triggered after {epoch+1} epochs")
                break

            epoch_time = time.time() - epoch_start
            logger.info(f"  Epoch time: {epoch_time:.1f}s")

        logger.info("\n" + "="*80)
        logger.info("Training complete!")
        logger.info("="*80)

        # Final test evaluation
        logger.info("\nEvaluating on test set...")
        test_metrics = self.validate()  # Use test_loader
        print_metrics(test_metrics, prefix="Test Set ")

        return test_metrics

    def save_checkpoint(self, filename: str, metrics: Dict):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename

        torch.save({
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'val_metrics': metrics
        }, checkpoint_path)


def main():
    """Main training script."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Train LayoutTransformer with configurable model and training settings'
    )
    parser.add_argument(
        '--model_config',
        type=str,
        default='configs/model_config.yaml',
        help='Path to model config YAML (relative to neural_models/)'
    )
    parser.add_argument(
        '--training_config',
        type=str,
        default='configs/training_config.yaml',
        help='Path to training config YAML (relative to neural_models/)'
    )
    args = parser.parse_args()

    # Resolve config paths
    base_dir = Path(__file__).parent.parent
    model_config_path = base_dir / args.model_config
    training_config_path = base_dir / args.training_config

    # Log which configs are being used
    logger.info("="*80)
    logger.info("CONFIGURATION")
    logger.info("="*80)
    logger.info(f"Model config: {model_config_path}")
    logger.info(f"Training config: {training_config_path}")
    logger.info("="*80 + "\n")

    # Load training config
    with open(training_config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    if device.type == 'cuda':
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Load model config
    with open(model_config_path, 'r') as f:
        full_config = yaml.safe_load(f)

    model_config = full_config['model']
    element_types = full_config['element_types']
    checkpointing = full_config['checkpointing']

    # Create model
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
    )

    # Create dataloaders
    layouts_path = Path(__file__).parent.parent / "data" / "processed" / "layouts.json"
    train_loader, val_loader, test_loader = create_dataloaders(
        layouts_path=str(layouts_path),
        batch_size=config['training']['batch_size'],
        num_workers=config['training']['num_workers']
    )

    # Create trainer
    trainer = LayoutTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        device=device
    )

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
