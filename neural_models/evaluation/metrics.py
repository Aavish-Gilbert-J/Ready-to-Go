"""
Evaluation Metrics for Layout Adaptation
Includes both regression metrics (R², MAE) and spatial awareness metrics (overlap rate).
"""

import numpy as np
import torch
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LayoutMetrics:
    """Compute comprehensive metrics for layout adaptation."""

    def __init__(self, denormalize: bool = True):
        """
        Initialize metrics computer.

        Args:
            denormalize: Whether to denormalize predictions for pixel-based metrics
        """
        self.denormalize = denormalize
        self.reset()

    def reset(self):
        """Reset accumulated metrics."""
        self.all_pred_positions = []
        self.all_true_positions = []
        self.all_pred_sizes = []
        self.all_true_sizes = []
        self.all_pred_bboxes = []
        self.all_container_dims = []
        self.all_padding_masks = []

        # Store layout-grouped data for overlap computation
        self.layout_pred_bboxes = []  # List of [n_valid, 4] tensors per layout
        self.layout_padding_masks = []  # List of [n_valid] masks per layout

    def update(
        self,
        pred_positions: torch.Tensor,
        pred_sizes: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_containers: torch.Tensor,
        padding_mask: torch.Tensor
    ):
        """
        Update metrics with batch predictions.

        Args:
            pred_positions: [B, L, 2] - predicted x, y (normalized)
            pred_sizes: [B, L, 2] - predicted width, height (normalized)
            target_bboxes: [B, L, 4] - ground truth x, y, w, h (normalized)
            target_containers: [B, 4] - target container dims (w, h, aspect, orientation)
            padding_mask: [B, L] - True = real element
        """
        # Move to CPU
        pred_positions = pred_positions.detach().cpu()
        pred_sizes = pred_sizes.detach().cpu()
        target_bboxes = target_bboxes.detach().cpu()
        target_containers = target_containers.detach().cpu()
        padding_mask = padding_mask.detach().cpu()

        # Process each sample in the batch individually to handle variable lengths
        batch_size = pred_positions.shape[0]
        for i in range(batch_size):
            # Get valid mask for this sample
            valid_mask = padding_mask[i]  # [L]
            n_valid = valid_mask.sum().item()

            if n_valid == 0:
                continue

            # Extract valid elements only (trim padding)
            valid_pred_pos = pred_positions[i, :n_valid]  # [n_valid, 2]
            valid_pred_size = pred_sizes[i, :n_valid]  # [n_valid, 2]
            valid_true_bbox = target_bboxes[i, :n_valid]  # [n_valid, 4]

            # Store flattened valid elements
            self.all_pred_positions.append(valid_pred_pos)
            self.all_true_positions.append(valid_true_bbox[:, :2])
            self.all_pred_sizes.append(valid_pred_size)
            self.all_true_sizes.append(valid_true_bbox[:, 2:])

            # Full bounding boxes
            valid_pred_bbox = torch.cat([valid_pred_pos, valid_pred_size], dim=-1)
            self.all_pred_bboxes.append(valid_pred_bbox)

            # Container dims (repeat for each valid element)
            self.all_container_dims.append(target_containers[i].unsqueeze(0).repeat(n_valid, 1))

            # Padding mask (all True since we filtered)
            self.all_padding_masks.append(torch.ones(n_valid, dtype=torch.bool))

            # Store layout-grouped data for overlap computation
            self.layout_pred_bboxes.append(valid_pred_bbox)  # [n_valid, 4]
            self.layout_padding_masks.append(torch.ones(n_valid, dtype=torch.bool))

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics.

        Returns:
            Dictionary of metrics
        """
        # Concatenate all samples (now flattened to [total_valid_elements, ...])
        pred_positions = torch.cat(self.all_pred_positions, dim=0)  # [N_total, 2]
        true_positions = torch.cat(self.all_true_positions, dim=0)  # [N_total, 2]
        pred_sizes = torch.cat(self.all_pred_sizes, dim=0)  # [N_total, 2]
        true_sizes = torch.cat(self.all_true_sizes, dim=0)  # [N_total, 2]
        pred_bboxes = torch.cat(self.all_pred_bboxes, dim=0)  # [N_total, 4]
        container_dims = torch.cat(self.all_container_dims, dim=0)  # [N_total, 4]

        # All elements are valid (padding already filtered in update())
        # Additional filter: remove elements with missing coordinates (marked as -1)
        valid_mask = (true_positions[:, 0] >= 0) & (true_positions[:, 1] >= 0)

        # === REGRESSION METRICS ===

        # Get valid predictions and targets
        pred_pos_flat = pred_positions[valid_mask].numpy()  # [n_valid, 2]
        true_pos_flat = true_positions[valid_mask].numpy()
        pred_size_flat = pred_sizes[valid_mask].numpy()
        true_size_flat = true_sizes[valid_mask].numpy()

        # Denormalize if needed (for pixel-based metrics)
        if self.denormalize:
            # Tensors are now [N_total, ...] (already flattened)
            container_w = container_dims[:, 0:1]  # [N_total, 1]
            container_h = container_dims[:, 1:2]  # [N_total, 1]

            pred_pos_denorm = pred_positions.clone()
            pred_pos_denorm[:, 0] *= container_w.squeeze(-1)
            pred_pos_denorm[:, 1] *= container_h.squeeze(-1)

            true_pos_denorm = true_positions.clone()
            true_pos_denorm[:, 0] *= container_w.squeeze(-1)
            true_pos_denorm[:, 1] *= container_h.squeeze(-1)

            pred_size_denorm = pred_sizes.clone()
            pred_size_denorm[:, 0] *= container_w.squeeze(-1)
            pred_size_denorm[:, 1] *= container_h.squeeze(-1)

            true_size_denorm = true_sizes.clone()
            true_size_denorm[:, 0] *= container_w.squeeze(-1)
            true_size_denorm[:, 1] *= container_h.squeeze(-1)

            pred_pos_flat_px = pred_pos_denorm[valid_mask].numpy()
            true_pos_flat_px = true_pos_denorm[valid_mask].numpy()
            pred_size_flat_px = pred_size_denorm[valid_mask].numpy()
            true_size_flat_px = true_size_denorm[valid_mask].numpy()
        else:
            pred_pos_flat_px = pred_pos_flat
            true_pos_flat_px = true_pos_flat
            pred_size_flat_px = pred_size_flat
            true_size_flat_px = true_size_flat

        # R² Score
        r2_position_x = r2_score(true_pos_flat_px[:, 0], pred_pos_flat_px[:, 0])
        r2_position_y = r2_score(true_pos_flat_px[:, 1], pred_pos_flat_px[:, 1])
        r2_position = (r2_position_x + r2_position_y) / 2

        r2_size_w = r2_score(true_size_flat_px[:, 0], pred_size_flat_px[:, 0])
        r2_size_h = r2_score(true_size_flat_px[:, 1], pred_size_flat_px[:, 1])
        r2_size = (r2_size_w + r2_size_h) / 2

        r2_overall = (r2_position + r2_size) / 2

        # MAE (Mean Absolute Error) in pixels
        mae_position_x = mean_absolute_error(true_pos_flat_px[:, 0], pred_pos_flat_px[:, 0])
        mae_position_y = mean_absolute_error(true_pos_flat_px[:, 1], pred_pos_flat_px[:, 1])
        mae_position = (mae_position_x + mae_position_y) / 2

        mae_size_w = mean_absolute_error(true_size_flat_px[:, 0], pred_size_flat_px[:, 0])
        mae_size_h = mean_absolute_error(true_size_flat_px[:, 1], pred_size_flat_px[:, 1])
        mae_size = (mae_size_w + mae_size_h) / 2

        mae_overall = (mae_position + mae_size) / 2

        # RMSE
        rmse_position = np.sqrt(mean_squared_error(true_pos_flat_px, pred_pos_flat_px))
        rmse_size = np.sqrt(mean_squared_error(true_size_flat_px, pred_size_flat_px))
        rmse_overall = (rmse_position + rmse_size) / 2

        # === SPATIAL AWARENESS METRICS (NEW!) ===

        overlap_rate, avg_overlap_iou = self.compute_overlap_metrics_from_list(
            self.layout_pred_bboxes
        )

        boundary_violation_rate = self.compute_boundary_violation_rate_from_list(
            self.layout_pred_bboxes
        )

        # Compile metrics
        metrics = {
            # R² Scores
            'r2_overall': r2_overall,
            'r2_position': r2_position,
            'r2_position_x': r2_position_x,
            'r2_position_y': r2_position_y,
            'r2_size': r2_size,
            'r2_size_w': r2_size_w,
            'r2_size_h': r2_size_h,

            # MAE (pixels)
            'mae_overall': mae_overall,
            'mae_position': mae_position,
            'mae_position_x': mae_position_x,
            'mae_position_y': mae_position_y,
            'mae_size': mae_size,
            'mae_size_w': mae_size_w,
            'mae_size_h': mae_size_h,

            # RMSE (pixels)
            'rmse_overall': rmse_overall,
            'rmse_position': rmse_position,
            'rmse_size': rmse_size,

            # Spatial Awareness Metrics (NEW!)
            'overlap_rate': overlap_rate,
            'avg_overlap_iou': avg_overlap_iou,
            'boundary_violation_rate': boundary_violation_rate
        }

        return metrics

    def compute_overlap_metrics(
        self,
        pred_bboxes: torch.Tensor,
        padding_masks: torch.Tensor,
        overlap_threshold: float = 0.0
    ) -> Tuple[float, float]:
        """
        Compute overlap rate and average overlap IoU.

        Args:
            pred_bboxes: [N, L, 4] - predicted bounding boxes
            padding_masks: [N, L] - valid element masks
            overlap_threshold: Min IoU to count as overlap

        Returns:
            Tuple of (overlap_rate, avg_overlap_iou)
            - overlap_rate: % of layouts with at least one overlap
            - avg_overlap_iou: Average IoU of overlapping pairs
        """
        n_layouts = pred_bboxes.shape[0]
        layouts_with_overlaps = 0
        total_overlap_iou = 0.0
        n_overlaps = 0

        for i in range(n_layouts):
            # Get valid elements
            valid_indices = torch.where(padding_masks[i])[0]
            n_valid = len(valid_indices)

            if n_valid < 2:
                continue

            bboxes = pred_bboxes[i, valid_indices]  # [n_valid, 4]

            # Check all pairs
            has_overlap = False
            for j in range(n_valid):
                for k in range(j + 1, n_valid):
                    iou = self.compute_iou(bboxes[j], bboxes[k])

                    if iou > overlap_threshold:
                        has_overlap = True
                        total_overlap_iou += iou
                        n_overlaps += 1

            if has_overlap:
                layouts_with_overlaps += 1

        overlap_rate = layouts_with_overlaps / n_layouts if n_layouts > 0 else 0.0
        avg_overlap_iou = total_overlap_iou / n_overlaps if n_overlaps > 0 else 0.0

        return overlap_rate, avg_overlap_iou

    def compute_iou(self, bbox1: torch.Tensor, bbox2: torch.Tensor) -> float:
        """Compute IoU between two bounding boxes."""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        # Corner coordinates
        x1_min, y1_min = x1, y1
        x1_max, y1_max = x1 + w1, y1 + h1
        x2_min, y2_min = x2, y2
        x2_max, y2_max = x2 + w2, y2 + h2

        # Intersection
        x_inter_min = max(x1_min, x2_min)
        y_inter_min = max(y1_min, y2_min)
        x_inter_max = min(x1_max, x2_max)
        y_inter_max = min(y1_max, y2_max)

        if x_inter_max <= x_inter_min or y_inter_max <= y_inter_min:
            return 0.0

        intersection = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min)

        # Union
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection

        iou = (intersection / (union + 1e-8)).item()
        return max(0.0, min(iou, 1.0))

    def compute_boundary_violation_rate(
        self,
        pred_bboxes: torch.Tensor,
        padding_masks: torch.Tensor
    ) -> float:
        """
        Compute % of elements that violate container boundaries.

        Args:
            pred_bboxes: [N, L, 4] - predicted bounding boxes (normalized)
            padding_masks: [N, L] - valid element masks

        Returns:
            Boundary violation rate (0 to 1)
        """
        x, y, w, h = pred_bboxes[..., 0], pred_bboxes[..., 1], pred_bboxes[..., 2], pred_bboxes[..., 3]

        # Check violations (normalized coords should be in [0, 1])
        violates = (
            (x < 0) | (y < 0) |
            (x + w > 1.0) | (y + h > 1.0)
        )

        # Count violations among valid elements
        valid_elements = padding_masks.sum().item()
        violations = (violates & padding_masks).sum().item()

        violation_rate = violations / valid_elements if valid_elements > 0 else 0.0

        return violation_rate

    def compute_overlap_metrics_from_list(
        self,
        layout_bboxes: List[torch.Tensor],
        overlap_threshold: float = 0.0
    ) -> Tuple[float, float]:
        """
        Compute overlap metrics from list of layout bboxes.

        Args:
            layout_bboxes: List of [n_valid, 4] tensors (one per layout)
            overlap_threshold: Min IoU to count as overlap

        Returns:
            Tuple of (overlap_rate, avg_overlap_iou)
        """
        n_layouts = len(layout_bboxes)
        layouts_with_overlaps = 0
        total_overlap_iou = 0.0
        n_overlaps = 0

        for bboxes in layout_bboxes:
            n_valid = bboxes.shape[0]

            if n_valid < 2:
                continue

            # Check all pairs
            has_overlap = False
            for j in range(n_valid):
                for k in range(j + 1, n_valid):
                    iou = self.compute_iou(bboxes[j], bboxes[k])

                    if iou > overlap_threshold:
                        has_overlap = True
                        total_overlap_iou += iou
                        n_overlaps += 1

            if has_overlap:
                layouts_with_overlaps += 1

        overlap_rate = layouts_with_overlaps / n_layouts if n_layouts > 0 else 0.0
        avg_overlap_iou = total_overlap_iou / n_overlaps if n_overlaps > 0 else 0.0

        return overlap_rate, avg_overlap_iou

    def compute_boundary_violation_rate_from_list(
        self,
        layout_bboxes: List[torch.Tensor]
    ) -> float:
        """
        Compute boundary violation rate from list of layout bboxes.

        Args:
            layout_bboxes: List of [n_valid, 4] tensors (one per layout)

        Returns:
            Boundary violation rate (0 to 1)
        """
        total_elements = 0
        total_violations = 0

        for bboxes in layout_bboxes:
            x, y, w, h = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]

            # Check violations (normalized coords should be in [0, 1])
            violates = (
                (x < 0) | (y < 0) |
                (x + w > 1.0) | (y + h > 1.0)
            )

            total_elements += bboxes.shape[0]
            total_violations += violates.sum().item()

        violation_rate = total_violations / total_elements if total_elements > 0 else 0.0

        return violation_rate


def print_metrics(metrics: Dict[str, float], prefix: str = ""):
    """Pretty print metrics."""
    print(f"\n{prefix}Evaluation Metrics:")
    print("=" * 60)

    # R² Scores
    print("\nR² Scores (Higher is better, max=1.0):")
    print(f"  Overall R²: {metrics['r2_overall']:.4f}")
    print(f"  Position R²: {metrics['r2_position']:.4f} (X: {metrics['r2_position_x']:.4f}, Y: {metrics['r2_position_y']:.4f})")
    print(f"  Size R²: {metrics['r2_size']:.4f} (W: {metrics['r2_size_w']:.4f}, H: {metrics['r2_size_h']:.4f})")

    # MAE
    print("\nMean Absolute Error (Lower is better, pixels):")
    print(f"  Overall MAE: {metrics['mae_overall']:.2f}px")
    print(f"  Position MAE: {metrics['mae_position']:.2f}px")
    print(f"  Size MAE: {metrics['mae_size']:.2f}px")

    # Spatial Awareness Metrics
    print("\nSpatial Awareness Metrics (NEW!):")
    print(f"  Overlap Rate: {metrics['overlap_rate']*100:.2f}% (Target: <5%)")
    print(f"  Avg Overlap IoU: {metrics['avg_overlap_iou']:.4f} (Lower is better)")
    print(f"  Boundary Violation Rate: {metrics['boundary_violation_rate']*100:.2f}% (Target: <2%)")

    print("=" * 60)


def main():
    """Test metrics computation."""
    print("Testing LayoutMetrics...")

    metrics_computer = LayoutMetrics(denormalize=True)

    # Create dummy predictions
    batch_size, seq_len = 8, 10

    for _ in range(3):  # 3 batches
        pred_positions = torch.rand(batch_size, seq_len, 2)
        pred_sizes = torch.rand(batch_size, seq_len, 2) * 0.3
        target_bboxes = torch.rand(batch_size, seq_len, 4)
        target_containers = torch.rand(batch_size, 4) * 1000  # Pixel dimensions
        target_containers[:, 2] = target_containers[:, 0] / target_containers[:, 1]  # Aspect ratio
        padding_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
        padding_mask[:, 7:] = False

        metrics_computer.update(
            pred_positions, pred_sizes, target_bboxes,
            target_containers, padding_mask
        )

    # Compute metrics
    metrics = metrics_computer.compute()

    # Print metrics
    print_metrics(metrics)

    print("\n✓ Metrics module working correctly")


if __name__ == "__main__":
    main()
