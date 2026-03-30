import argparse
import inspect
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch import Tensor
from torch.optim import Adam

from cradlenet.models.ecg_transformer_tabular import ECGTransformerWithTabular


class ECGTransformerWithTabularModule(LightningModule):
    PARSER_GROUP_NAME = "ECGTransformerWithTabular"
    MODEL_KWARGS = inspect.getfullargspec(ECGTransformerWithTabular).args

    def __init__(
        self,
        model_kwargs: Dict,
        lr: float,
        binary: bool = True,
        pos_weight: Optional[Tensor] = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = ECGTransformerWithTabular(**model_kwargs)
        self.lr = lr
        self.binary = binary
        self.pos_weight = (
            nn.Parameter(pos_weight, requires_grad=False) if pos_weight is not None else pos_weight
        )

    @classmethod
    def add_model_specific_args(cls, parent_parser: argparse.ArgumentParser):
        parser = parent_parser.add_argument_group(cls.PARSER_GROUP_NAME)
        parser.add_argument("--dropout_value", default=0.1, type=float, help="dropout fraction")
        parser.add_argument("--num_classes", default=1, type=int, help="number of output classes")
        parser.add_argument("--input_channels", default=12, type=int, help="number of ECG leads")
        parser.add_argument("--len_tabular_feature_vector", default=7, type=int)
        parser.add_argument("--input_length", default=2500, type=int, help="waveform length")
        parser.add_argument("--patch_size", default=25, type=int, help="Transformer patch size")
        parser.add_argument("--embed_dim", default=768, type=int, help="token embedding size")
        parser.add_argument("--num_heads", default=8, type=int, help="attention heads")
        parser.add_argument("--num_layers", default=8, type=int, help="transformer layers")
        parser.add_argument("--mlp_ratio", default=4, type=int, help="FFN expansion ratio")
        parser.add_argument("--tabular_hidden_dim", default=64, type=int)
        parser.add_argument("--fusion_hidden_dim", default=256, type=int)
        return parent_parser

    def configure_optimizers(self):
        return Adam(
            self.parameters(), lr=self.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return torch.sigmoid(logits) if self.binary else torch.softmax(logits, dim=-1)

    def training_step(self, batch, batch_idx):
        if len(batch) == 3:
            features = (batch[0], batch[2])
        else:
            features = batch[0]
        labels = batch[1]

        logits = self.model(features)
        if self.binary:
            loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=self.pos_weight)
        else:
            loss = F.cross_entropy(logits, labels, weight=self.pos_weight)
        return {"loss": loss, "logits": logits.detach()}

    def validation_step(self, batch, batch_idx):
        if len(batch) == 3:
            features = (batch[0], batch[2])
        else:
            features = batch[0]
        labels = batch[1]

        logits = self.model(features)
        if self.binary:
            loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=self.pos_weight)
        else:
            loss = F.cross_entropy(logits, labels, weight=self.pos_weight)
        return {"loss": loss, "logits": logits.detach()}

    def predict_step(self, batch, predict_step):
        return {"probs": self.forward(batch)}
