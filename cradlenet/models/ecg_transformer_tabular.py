from typing import Tuple

import torch
import torch.nn as nn


class ECGTransformerWithTabular(nn.Module):
    """Patch-based ECG Transformer with late tabular fusion."""

    def __init__(
        self,
        len_tabular_feature_vector: int,
        input_channels: int = 12,
        num_classes: int = 12,
        input_length: int = 2500,
        patch_size: int = 25,
        embed_dim: int = 768,
        num_heads: int = 8,
        num_layers: int = 8,
        mlp_ratio: int = 4,
        dropout_value: float = 0.1,
        tabular_hidden_dim: int = 32,
        fusion_hidden_dim: int = 128,
    ):
        super().__init__()
        if input_length % patch_size != 0:
            raise ValueError(
                f"input_length={input_length} must be divisible by patch_size={patch_size}"
            )
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}")

        self.input_length = input_length
        self.patch_size = patch_size
        self.num_patches = input_length // patch_size

        self.patch_embed = nn.Conv1d(
            input_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.input_dropout = nn.Dropout(dropout_value)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * mlp_ratio,
            dropout=dropout_value,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        self.tabular_head = nn.Sequential(
            nn.Linear(len_tabular_feature_vector, tabular_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_value),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(embed_dim + tabular_hidden_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_value),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x_and_tabular: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x, tabular = x_and_tabular
        x = torch.transpose(x, 2, 3)
        x = torch.squeeze(x, 1)
        if x.shape[-1] != self.input_length:
            raise ValueError(
                f"Expected waveform length {self.input_length}, got {x.shape[-1]}"
            )

        x = self.patch_embed(x)  # [B, embed_dim, num_patches]
        x = x.transpose(1, 2)  # [B, num_patches, embed_dim]

        batch_size = x.shape[0]
        cls_token = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.pos_embed[:, : x.shape[1]]
        x = self.input_dropout(x)
        x = self.encoder(x)
        x = self.norm(x)

        cls_representation = x[:, 0]
        tabular_representation = self.tabular_head(tabular)
        fused = torch.cat((cls_representation, tabular_representation), dim=1)
        out = self.fusion_head(fused)
        return torch.squeeze(out, 1)

if __name__ == '__main__':
    model = ECGTransformerWithTabular(len_tabular_feature_vector=7)
    print(model)
