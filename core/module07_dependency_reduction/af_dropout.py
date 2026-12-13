"""Train-time grouped dropout for the two population-frequency tokens."""
from __future__ import annotations

import torch

from core.module06_architecture_experiments.cross_attention_3modal_experiment import (
    CrossAttentionThreeModalities,
)

AF_FEATURES = ("AF", "gnomADe_AF")


class AFDropoutCrossAttention(CrossAttentionThreeModalities):
    """Use one Bernoulli draw per variant to mask both AF tokens."""

    def __init__(self, dimensions, config, bio_columns):
        super().__init__(
            dimensions["token_dna"], dimensions["token_protein"],
            dimensions["bio"], dimensions["geometry"], config,
        )
        self.af_dropout_probability = float(config["af_dropout_probability"])
        if not 0.0 < self.af_dropout_probability < 1.0:
            raise ValueError("Grouped AF dropout probability must be between 0 and 1.")
        if len(bio_columns) != dimensions["bio"] or len(bio_columns) <= len(AF_FEATURES):
            raise ValueError("AF dropout requires the ordered bio columns and at least one non-AF feature.")
        self.af_indices = [bio_columns.index(name) for name in AF_FEATURES]

    def _bio_token_mask(self, bio_tokens):
        mask = super()._bio_token_mask(bio_tokens)
        if self.training:
            keep_af = torch.rand((mask.shape[0], 1), device=mask.device) >= self.af_dropout_probability
            mask[:, self.af_indices] = keep_af
        return mask
