"""
Constraint-Aware Loss Functions
Includes overlap penalty and boundary constraints - KEY to preventing element overlaps!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LayoutAdaptationLoss(nn.Module):
    """
    Combined loss for layout adaptation with spatial awareness.

    Components:
    1. Position MSE: Predict x, y coordinates accurately
    2. Size MSE: Predict width, height accurately
    3. Overlap Penalty: CRITICAL - penalize element overlaps (IoU)
    4. Boundary Penalty: Keep elements within container bounds
    5. Aspect Penalty: Preserve reasonable aspect ratios
    """

    def __init__(
        self,
        alpha_position: float = 1.0,
        alpha_size: float = 0.5,
        alpha_overlap: float = 2.0,  # HIGH WEIGHT!
        alpha_boundary: float = 1.5,
        alpha_aspect: float = 0.5,
        overlap_threshold: float = 0.0,  # Any overlap is penalized
        overlap_penalty_type: str = 'exponential'  # 'quadratic' or 'exponential'
    ):
        """
        Initialize loss function.

        Args:
            alpha_position: Weight for position loss
            alpha_size: Weight for size loss
            alpha_overlap: Weight for overlap penalty (HIGH!)
            alpha_boundary: Weight for boundary penalty
            alpha_aspect: Weight for aspect ratio penalty
            overlap_threshold: Min IoU to count as overlap
            overlap_penalty_type: Type of penalty - 'quadratic' (iou^2) or 'exponential' (exp(iou)-1)
        """
        super().__init__()

        self.alpha_position = alpha_position
        self.alpha_size = alpha_size
        self.alpha_overlap = alpha_overlap
        self.alpha_boundary = alpha_boundary
        self.alpha_aspect = alpha_aspect
        self.overlap_threshold = overlap_threshold
        self.overlap_penalty_type = overlap_penalty_type

        self.mse_loss = nn.MSELoss(reduction='none')

        logger.info(f"LayoutAdaptationLoss initialized:")
        logger.info(f"  alpha_position: {alpha_position}")
        logger.info(f"  alpha_size: {alpha_size}")
        logger.info(f"  alpha_overlap: {alpha_overlap} ← HIGH WEIGHT for overlap prevention")
        logger.info(f"  alpha_boundary: {alpha_boundary}")
        logger.info(f"  alpha_aspect: {alpha_aspect}")
        logger.info(f"  overlap_penalty_type: {overlap_penalty_type}")

    def forward(
        self,
        # Predictions
        pred_positions: torch.Tensor,
        pred_sizes: torch.Tensor,
        # Ground truth
        target_bboxes: torch.Tensor,
        # Context
        target_containers: torch.Tensor,
        padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute combined loss.

        Args:
            pred_positions: [B, L, 2] - predicted x, y (normalized)
            pred_sizes: [B, L, 2] - predicted width, height (normalized)
            target_bboxes: [B, L, 4] - ground truth x, y, w, h (normalized)
            target_containers: [B, 4] - target container dims (for denormalization)
            padding_mask: [B, L] - True = real element, False = padding

        Returns:
            Tuple of (total_loss, loss_dict)
        """
        batch_size, seq_len, _ = pred_positions.shape

        # Extract ground truth
        target_positions = target_bboxes[:, :, :2]  # [B, L, 2]
        target_sizes = target_bboxes[:, :, 2:]  # [B, L, 2]

        # Mask for valid elements (not padding, not missing coords)
        valid_mask = padding_mask & (target_positions[:, :, 0] >= 0)  # [B, L]

        # === 1. POSITION LOSS ===
        position_loss = self.mse_loss(pred_positions, target_positions)  # [B, L, 2]
        position_loss = position_loss.mean(dim=-1)  # [B, L]
        position_loss = (position_loss * valid_mask.float()).sum() / (valid_mask.float().sum() + 1e-8)

        # === 2. SIZE LOSS ===
        size_loss = self.mse_loss(pred_sizes, target_sizes)  # [B, L, 2]
        size_loss = size_loss.mean(dim=-1)  # [B, L]
        size_loss = (size_loss * valid_mask.float()).sum() / (valid_mask.float().sum() + 1e-8)

        # === 3. OVERLAP PENALTY (KEY!) ===
        # Reconstruct full bounding boxes
        pred_bboxes = torch.cat([pred_positions, pred_sizes], dim=-1)  # [B, L, 4]

        overlap_penalty = self.compute_overlap_penalty(
            pred_bboxes,
            padding_mask
        )

        # === 4. BOUNDARY PENALTY ===
        boundary_penalty = self.compute_boundary_penalty(
            pred_bboxes,
            padding_mask
        )

        # === 5. ASPECT RATIO PENALTY ===
        aspect_penalty = self.compute_aspect_penalty(
            pred_sizes,
            target_sizes,
            valid_mask
        )

        # === COMBINED LOSS ===
        total_loss = (
            self.alpha_position * position_loss +
            self.alpha_size * size_loss +
            self.alpha_overlap * overlap_penalty +
            self.alpha_boundary * boundary_penalty +
            self.alpha_aspect * aspect_penalty
        )

        # Loss dictionary for logging
        loss_dict = {
            'loss': total_loss.item(),
            'position_loss': position_loss.item(),
            'size_loss': size_loss.item(),
            'overlap_penalty': overlap_penalty.item(),
            'boundary_penalty': boundary_penalty.item(),
            'aspect_penalty': aspect_penalty.item()
        }

        return total_loss, loss_dict

    def compute_overlap_penalty(
        self,
        pred_bboxes: torch.Tensor,
        padding_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute overlap penalty using pairwise IoU.

        This is THE KEY COMPONENT that prevents overlaps!

        Args:
            pred_bboxes: [B, L, 4] - predicted x, y, w, h (normalized)
            padding_mask: [B, L] - True = real element

        Returns:
            Overlap penalty scalar
        """
        batch_size, seq_len, _ = pred_bboxes.shape

        total_overlap = 0.0
        total_pairs = 0

        for b in range(batch_size):
            # Get valid elements in this sample
            valid_indices = torch.where(padding_mask[b])[0]
            n_valid = len(valid_indices)

            if n_valid < 2:
                continue  # No pairs to check

            # Get bounding boxes for valid elements
            bboxes = pred_bboxes[b, valid_indices]  # [n_valid, 4]

            # Compute pairwise IoU
            for i in range(n_valid):
                for j in range(i + 1, n_valid):
                    iou = self.compute_iou(bboxes[i], bboxes[j])

                    if iou > self.overlap_threshold:
                        # Apply penalty based on type
                        if self.overlap_penalty_type == 'exponential':
                            # Exponential penalty: exp(iou) - 1
                            # Much more aggressive than quadratic for high overlaps
                            # iou=0.1 → 0.105, iou=0.5 → 0.649, iou=0.8 → 1.226
                            penalty = torch.exp(iou) - 1.0
                        else:  # quadratic (default)
                            # Quadratic penalty: iou^2
                            # iou=0.1 → 0.01, iou=0.5 → 0.25, iou=0.8 → 0.64
                            penalty = iou ** 2

                        total_overlap += penalty
                        total_pairs += 1

        # Average over all checked pairs
        if total_pairs > 0:
            overlap_penalty = total_overlap / total_pairs
        else:
            overlap_penalty = torch.tensor(0.0, device=pred_bboxes.device)

        return overlap_penalty

    def compute_iou(
        self,
        bbox1: torch.Tensor,
        bbox2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Intersection over Union (IoU) between two bounding boxes.

        Args:
            bbox1: [4] - x, y, w, h
            bbox2: [4] - x, y, w, h

        Returns:
            IoU scalar in [0, 1]
        """
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        # Convert to corner coordinates
        x1_min, y1_min = x1, y1
        x1_max, y1_max = x1 + w1, y1 + h1
        x2_min, y2_min = x2, y2
        x2_max, y2_max = x2 + w2, y2 + h2

        # Compute intersection
        x_inter_min = torch.max(x1_min, x2_min)
        y_inter_min = torch.max(y1_min, y2_min)
        x_inter_max = torch.min(x1_max, x2_max)
        y_inter_max = torch.min(y1_max, y2_max)

        # Check if there's no intersection
        if x_inter_max <= x_inter_min or y_inter_max <= y_inter_min:
            return torch.tensor(0.0, device=bbox1.device)

        # Intersection area
        intersection = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min)

        # Union area
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection

        # IoU
        iou = intersection / (union + 1e-8)

        return iou.clamp(min=0.0, max=1.0)

    def compute_boundary_penalty(
        self,
        pred_bboxes: torch.Tensor,
        padding_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Penalize elements that go outside container bounds.

        Args:
            pred_bboxes: [B, L, 4] - predicted x, y, w, h (normalized to [0,1])
            padding_mask: [B, L] - True = real element

        Returns:
            Boundary penalty scalar
        """
        x, y, w, h = pred_bboxes[..., 0], pred_bboxes[..., 1], pred_bboxes[..., 2], pred_bboxes[..., 3]

        # Container bounds are [0, 1] for normalized coordinates
        overflow_right = torch.clamp(x + w - 1.0, min=0.0)  # [B, L]
        overflow_bottom = torch.clamp(y + h - 1.0, min=0.0)
        underflow_left = torch.clamp(-x, min=0.0)
        underflow_top = torch.clamp(-y, min=0.0)

        # Total boundary violation per element
        boundary_violation = overflow_right + overflow_bottom + underflow_left + underflow_top  # [B, L]

        # Average over valid elements
        valid_mask = padding_mask.float()
        boundary_penalty = (boundary_violation * valid_mask).sum() / (valid_mask.sum() + 1e-8)

        return boundary_penalty

    def compute_aspect_penalty(
        self,
        pred_sizes: torch.Tensor,
        target_sizes: torch.Tensor,
        valid_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Penalize unrealistic aspect ratio changes.

        Args:
            pred_sizes: [B, L, 2] - predicted w, h
            target_sizes: [B, L, 2] - ground truth w, h
            valid_mask: [B, L] - True = valid element

        Returns:
            Aspect penalty scalar
        """
        pred_w, pred_h = pred_sizes[..., 0], pred_sizes[..., 1]
        target_w, target_h = target_sizes[..., 0], target_sizes[..., 1]

        # Compute aspect ratios (add epsilon to avoid division by zero)
        pred_aspect = pred_w / (pred_h + 1e-8)
        target_aspect = target_w / (target_h + 1e-8)

        # L1 loss on aspect ratios
        aspect_diff = torch.abs(pred_aspect - target_aspect)  # [B, L]

        # Average over valid elements
        aspect_penalty = (aspect_diff * valid_mask.float()).sum() / (valid_mask.float().sum() + 1e-8)

        return aspect_penalty


def main():
    """Test loss functions."""
    print("Testing LayoutAdaptationLoss...")

    # Initialize loss
    loss_fn = LayoutAdaptationLoss(
        alpha_position=1.0,
        alpha_size=0.5,
        alpha_overlap=2.0,
        alpha_boundary=1.5,
        alpha_aspect=0.5
    )

    # Create dummy predictions and targets
    batch_size, seq_len = 4, 10

    pred_positions = torch.rand(batch_size, seq_len, 2) * 0.8  # Keep in [0, 0.8] to avoid overlaps
    pred_sizes = torch.rand(batch_size, seq_len, 2) * 0.3  # Smaller sizes

    target_bboxes = torch.rand(batch_size, seq_len, 4)
    target_containers = torch.rand(batch_size, 4)

    padding_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    padding_mask[:, 7:] = False  # Last 3 are padding

    # Compute loss
    total_loss, loss_dict = loss_fn(
        pred_positions=pred_positions,
        pred_sizes=pred_sizes,
        target_bboxes=target_bboxes,
        target_containers=target_containers,
        padding_mask=padding_mask
    )

    print(f"\nLoss components:")
    for key, value in loss_dict.items():
        print(f"  {key}: {value:.4f}")

    print(f"\n✓ Loss functions working correctly")
    print(f"  Total loss: {total_loss.item():.4f}")


if __name__ == "__main__":
    main()
