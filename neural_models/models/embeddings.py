"""
Element Embeddings Module
Encodes element types, positions, sizes, and container context into dense vectors.
"""

import torch
import torch.nn as nn
import math
from typing import Dict, Optional


class ElementEmbedding(nn.Module):
    """
    Embed element features into dense vectors.

    Combines:
    - Element type embedding (learned)
    - Position embedding (MLP)
    - Size embedding (MLP)
    - Relative position embedding (MLP)
    """

    def __init__(
        self,
        d_model: int = 256,
        n_element_types: int = 5,
        type_embedding_dim: int = 64,
        position_embedding_dim: int = 64,
        dropout: float = 0.1
    ):
        """
        Initialize element embedding.

        Args:
            d_model: Output embedding dimension
            n_element_types: Number of element types
            type_embedding_dim: Dimension for type embedding
            position_embedding_dim: Dimension for position/size embeddings
            dropout: Dropout rate
        """
        super().__init__()

        self.d_model = d_model

        # Element type embedding (learned lookup table)
        self.type_embedding = nn.Embedding(n_element_types, type_embedding_dim)

        # Position embedding (bbox: x, y, w, h)
        self.position_mlp = nn.Sequential(
            nn.Linear(4, position_embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(position_embedding_dim, position_embedding_dim)
        )

        # Relative position embedding (rel_x, rel_y, rel_w, rel_h)
        self.rel_position_mlp = nn.Sequential(
            nn.Linear(4, position_embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(position_embedding_dim, position_embedding_dim)
        )

        # Combine all embeddings
        combined_dim = type_embedding_dim + position_embedding_dim * 2
        self.projection = nn.Linear(combined_dim, d_model)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        element_types: torch.Tensor,
        source_bboxes: torch.Tensor,
        rel_positions: torch.Tensor,
        has_absolute_coords: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            element_types: [batch_size, seq_len] (long)
            source_bboxes: [batch_size, seq_len, 4] (float) - x, y, w, h
            rel_positions: [batch_size, seq_len, 4] (float) - rel_x, rel_y, rel_w, rel_h
            has_absolute_coords: [batch_size, seq_len] (bool) - optional mask

        Returns:
            Element embeddings: [batch_size, seq_len, d_model]
        """
        # Type embedding
        type_emb = self.type_embedding(element_types)  # [B, L, type_dim]

        # Position embedding (handle missing coords with sentinel -1.0)
        pos_emb = self.position_mlp(source_bboxes)  # [B, L, pos_dim]

        # Relative position embedding
        rel_pos_emb = self.rel_position_mlp(rel_positions)  # [B, L, pos_dim]

        # Concatenate all embeddings
        combined = torch.cat([type_emb, pos_emb, rel_pos_emb], dim=-1)  # [B, L, combined_dim]

        # Project to d_model
        output = self.projection(combined)  # [B, L, d_model]

        # Apply dropout and layer norm
        output = self.dropout(output)
        output = self.layer_norm(output)

        return output


class ContainerEmbedding(nn.Module):
    """
    Embed container (template) features.

    Encodes:
    - Container dimensions (width, height, aspect_ratio)
    - Orientation (landscape/portrait/square)
    - Transform features (scale_x, scale_y, aspect_change)
    """

    def __init__(
        self,
        d_model: int = 256,
        dropout: float = 0.1
    ):
        """
        Initialize container embedding.

        Args:
            d_model: Output embedding dimension
            dropout: Dropout rate
        """
        super().__init__()

        self.d_model = d_model

        # Source container embedding
        self.source_mlp = nn.Sequential(
            nn.Linear(4, 64),  # width, height, aspect, orientation
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 128)
        )

        # Target container embedding
        self.target_mlp = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 128)
        )

        # Transform features embedding
        self.transform_mlp = nn.Sequential(
            nn.Linear(3, 32),  # scale_x, scale_y, aspect_change
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 64)
        )

        # Combine all
        self.projection = nn.Linear(128 + 128 + 64, d_model)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        source_containers: torch.Tensor,
        target_containers: torch.Tensor,
        transform_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            source_containers: [batch_size, 4] (w, h, aspect, orientation)
            target_containers: [batch_size, 4]
            transform_features: [batch_size, 3] (scale_x, scale_y, aspect_change)

        Returns:
            Container embedding: [batch_size, d_model]
        """
        # Encode containers
        source_emb = self.source_mlp(source_containers)  # [B, 128]
        target_emb = self.target_mlp(target_containers)  # [B, 128]

        # Encode transform
        transform_emb = self.transform_mlp(transform_features)  # [B, 64]

        # Concatenate
        combined = torch.cat([source_emb, target_emb, transform_emb], dim=-1)  # [B, 320]

        # Project to d_model
        output = self.projection(combined)  # [B, d_model]

        # Apply dropout and layer norm
        output = self.dropout(output)
        output = self.layer_norm(output)

        return output


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for sequence position.

    Adds position information to element embeddings.
    """

    def __init__(self, d_model: int = 256, max_len: int = 20, dropout: float = 0.1):
        """
        Initialize positional encoding.

        Args:
            d_model: Embedding dimension
            max_len: Maximum sequence length
            dropout: Dropout rate
        """
        super().__init__()

        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: [batch_size, seq_len, d_model]

        Returns:
            x + positional encoding: [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


def main():
    """Test embeddings modules."""
    batch_size = 4
    seq_len = 10
    d_model = 256

    # Test ElementEmbedding
    print("Testing ElementEmbedding...")
    elem_emb = ElementEmbedding(d_model=d_model, n_element_types=5)

    element_types = torch.randint(0, 5, (batch_size, seq_len))
    source_bboxes = torch.rand(batch_size, seq_len, 4)
    rel_positions = torch.rand(batch_size, seq_len, 4)

    elem_output = elem_emb(element_types, source_bboxes, rel_positions)
    print(f"  Output shape: {elem_output.shape}")
    assert elem_output.shape == (batch_size, seq_len, d_model)
    print("  ✓ ElementEmbedding passed")

    # Test ContainerEmbedding
    print("\nTesting ContainerEmbedding...")
    cont_emb = ContainerEmbedding(d_model=d_model)

    source_containers = torch.rand(batch_size, 4)
    target_containers = torch.rand(batch_size, 4)
    transform_features = torch.rand(batch_size, 3)

    cont_output = cont_emb(source_containers, target_containers, transform_features)
    print(f"  Output shape: {cont_output.shape}")
    assert cont_output.shape == (batch_size, d_model)
    print("  ✓ ContainerEmbedding passed")

    # Test PositionalEncoding
    print("\nTesting PositionalEncoding...")
    pos_enc = PositionalEncoding(d_model=d_model, max_len=20)

    x = torch.rand(batch_size, seq_len, d_model)
    pos_output = pos_enc(x)
    print(f"  Output shape: {pos_output.shape}")
    assert pos_output.shape == (batch_size, seq_len, d_model)
    print("  ✓ PositionalEncoding passed")

    print("\n✓ All embedding modules working correctly")


if __name__ == "__main__":
    main()
