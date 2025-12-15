"""
LayoutTransformer - Neural Network for Template Layout Adaptation with Spatial Awareness
Optimized for RTX 3050 (8GB VRAM)
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from typing import Dict, Tuple, Optional
import logging

from .embeddings import ElementEmbedding, ContainerEmbedding, PositionalEncoding

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LayoutTransformer(nn.Module):
    """
    Transformer-based model for layout adaptation.

    Architecture:
    1. Encoder: Processes source layout with spatial context
    2. Decoder: Generates target layout autoregressively
    3. Output heads: Predict position (x,y) and size (w,h)
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_encoder_layers: int = 4,
        n_decoder_layers: int = 4,
        d_ff: int = 1024,
        n_element_types: int = 5,
        dropout: float = 0.1,
        max_seq_length: int = 15,
        use_gradient_checkpointing: bool = True
    ):
        """
        Initialize LayoutTransformer.

        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            n_encoder_layers: Number of encoder layers
            n_decoder_layers: Number of decoder layers
            d_ff: Feed-forward dimension
            n_element_types: Number of element types
            dropout: Dropout rate
            max_seq_length: Maximum elements per layout
            use_gradient_checkpointing: Enable gradient checkpointing for memory savings
        """
        super().__init__()

        self.d_model = d_model
        self.use_gradient_checkpointing = use_gradient_checkpointing

        # Embeddings
        self.element_embedding = ElementEmbedding(
            d_model=d_model,
            n_element_types=n_element_types,
            dropout=dropout
        )

        self.container_embedding = ContainerEmbedding(
            d_model=d_model,
            dropout=dropout
        )

        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            max_len=max_seq_length,
            dropout=dropout
        )

        # Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='relu',
            batch_first=True,
            norm_first=True  # Pre-LN for stability
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_encoder_layers
        )

        # Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='relu',
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=n_decoder_layers
        )

        # Output heads
        self.position_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)  # x, y
        )

        self.size_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)  # width, height
        )

        # Initialize weights
        self._init_weights()

        logger.info(f"LayoutTransformer initialized:")
        logger.info(f"  d_model: {d_model}, n_heads: {n_heads}")
        logger.info(f"  Encoder layers: {n_encoder_layers}, Decoder layers: {n_decoder_layers}")
        logger.info(f"  Parameters: {sum(p.numel() for p in self.parameters()):,}")

    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        # Source layout
        source_containers: torch.Tensor,
        source_element_types: torch.Tensor,
        source_bboxes: torch.Tensor,
        source_rel_positions: torch.Tensor,
        # Target layout context
        target_containers: torch.Tensor,
        transform_features: torch.Tensor,
        # Masks
        src_padding_mask: Optional[torch.Tensor] = None,
        tgt_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            source_containers: [B, 4] - source container dims
            source_element_types: [B, L] - element type indices
            source_bboxes: [B, L, 4] - source bounding boxes
            source_rel_positions: [B, L, 4] - relative positions
            target_containers: [B, 4] - target container dims
            transform_features: [B, 3] - scale_x, scale_y, aspect_change
            src_padding_mask: [B, L] - True = real element, False = padding
            tgt_padding_mask: [B, L] - decoder padding mask

        Returns:
            Tuple of (predicted_positions, predicted_sizes)
            - predicted_positions: [B, L, 2] - x, y coordinates
            - predicted_sizes: [B, L, 2] - width, height
        """
        batch_size, seq_len = source_element_types.shape

        # === ENCODER ===

        # Embed source elements
        src_emb = self.element_embedding(
            source_element_types,
            source_bboxes,
            source_rel_positions
        )  # [B, L, d_model]

        # Add positional encoding
        src_emb = self.positional_encoding(src_emb)

        # Add container context (broadcast to all elements)
        container_emb = self.container_embedding(
            source_containers,
            target_containers,
            transform_features
        )  # [B, d_model]
        container_emb = container_emb.unsqueeze(1)  # [B, 1, d_model]
        src_emb = src_emb + container_emb  # Broadcast add

        # Encode
        # Convert padding mask: True (real) → False (don't mask), False (padding) → True (mask)
        src_key_padding_mask = ~src_padding_mask if src_padding_mask is not None else None

        if self.use_gradient_checkpointing and self.training:
            # Gradient checkpointing for memory savings
            memory = checkpoint(
                self.encoder,
                src_emb,
                src_key_padding_mask=src_key_padding_mask,
                use_reentrant=False
            )
        else:
            memory = self.encoder(
                src_emb,
                src_key_padding_mask=src_key_padding_mask
            )  # [B, L, d_model]

        # === DECODER ===

        # For teacher forcing, use source element types as decoder input
        # (In inference, this would be generated autoregressively)
        tgt_emb = self.element_embedding(
            source_element_types,
            source_bboxes,  # Will be replaced by predicted in inference
            source_rel_positions
        )  # [B, L, d_model]

        tgt_emb = self.positional_encoding(tgt_emb)
        tgt_emb = tgt_emb + container_emb  # Add target context

        # Decode
        tgt_key_padding_mask = ~tgt_padding_mask if tgt_padding_mask is not None else None

        if self.use_gradient_checkpointing and self.training:
            decoder_output = checkpoint(
                self.decoder,
                tgt_emb,
                memory,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=src_key_padding_mask,
                use_reentrant=False
            )
        else:
            decoder_output = self.decoder(
                tgt_emb,
                memory,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=src_key_padding_mask
            )  # [B, L, d_model]

        # === OUTPUT HEADS ===

        # Predict positions (x, y)
        predicted_positions = self.position_head(decoder_output)  # [B, L, 2]

        # Predict sizes (width, height)
        predicted_sizes = self.size_head(decoder_output)  # [B, L, 2]

        # Apply sigmoid to positions (constrain to [0, 1] for normalized coordinates)
        predicted_positions = torch.sigmoid(predicted_positions)

        # Use softplus for sizes (ensures positive values without upper bound)
        # softplus(x) = log(1 + exp(x)) → positive values, no artificial ceiling
        # This allows model to predict natural size ratios without sigmoid's [0,1] constraint
        predicted_sizes = torch.nn.functional.softplus(predicted_sizes)

        return predicted_positions, predicted_sizes

    def predict(
        self,
        source_containers: torch.Tensor,
        source_element_types: torch.Tensor,
        source_bboxes: torch.Tensor,
        source_rel_positions: torch.Tensor,
        target_containers: torch.Tensor,
        transform_features: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Inference mode (no teacher forcing).

        Args:
            Same as forward()

        Returns:
            Tuple of (predicted_positions, predicted_sizes)
        """
        self.eval()
        with torch.no_grad():
            predicted_positions, predicted_sizes = self.forward(
                source_containers=source_containers,
                source_element_types=source_element_types,
                source_bboxes=source_bboxes,
                source_rel_positions=source_rel_positions,
                target_containers=target_containers,
                transform_features=transform_features,
                src_padding_mask=src_padding_mask,
                tgt_padding_mask=src_padding_mask  # Same mask for now
            )

        return predicted_positions, predicted_sizes


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    """Test LayoutTransformer."""
    print("Testing LayoutTransformer...")

    # Model config (RTX 3050 optimized)
    config = {
        'd_model': 256,
        'n_heads': 8,
        'n_encoder_layers': 4,
        'n_decoder_layers': 4,
        'd_ff': 1024,
        'n_element_types': 5,
        'dropout': 0.1,
        'max_seq_length': 15
    }

    model = LayoutTransformer(**config)

    # Test forward pass
    batch_size = 4
    seq_len = 10

    # Create dummy inputs
    source_containers = torch.rand(batch_size, 4)
    target_containers = torch.rand(batch_size, 4)
    transform_features = torch.rand(batch_size, 3)

    source_element_types = torch.randint(0, 5, (batch_size, seq_len))
    source_bboxes = torch.rand(batch_size, seq_len, 4)
    source_rel_positions = torch.rand(batch_size, seq_len, 4)

    src_padding_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    src_padding_mask[:, 7:] = False  # Last 3 elements are padding

    # Forward pass
    pred_positions, pred_sizes = model(
        source_containers=source_containers,
        source_element_types=source_element_types,
        source_bboxes=source_bboxes,
        source_rel_positions=source_rel_positions,
        target_containers=target_containers,
        transform_features=transform_features,
        src_padding_mask=src_padding_mask,
        tgt_padding_mask=src_padding_mask
    )

    print(f"\nOutput shapes:")
    print(f"  Predicted positions: {pred_positions.shape}")
    print(f"  Predicted sizes: {pred_sizes.shape}")

    assert pred_positions.shape == (batch_size, seq_len, 2)
    assert pred_sizes.shape == (batch_size, seq_len, 2)

    print(f"\n✓ LayoutTransformer working correctly")
    print(f"  Total parameters: {count_parameters(model):,}")
    print(f"  Estimated VRAM: ~{count_parameters(model) * 4 / 1024**2:.1f} MB (FP32)")
    print(f"  Estimated VRAM: ~{count_parameters(model) * 2 / 1024**2:.1f} MB (FP16)")


if __name__ == "__main__":
    main()
