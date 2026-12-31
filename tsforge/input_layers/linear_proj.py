import torch
import torch.nn as nn

from ..common._modules import PositionalEncoding


class LinearProjectionLayer(nn.Module):
    """
    Embeds each patch and adds a positional encoding (`input_layer: linear_proj`).

    Maps [B, C, patches, patch_len] to [B, C, patches, hidden_size]. All channels share the
    same weights.

    Parameters
    ----------
    config : object
        Uses `patch_len`, `hidden_size`, `pe_type`, `learn_pe` and `dropout`.
    """
    def __init__(self, config):
        super().__init__()
        self.linear  = nn.Linear(config.patch_len, config.hidden_size)
        self.pos_enc = PositionalEncoding(
            pe_type = config.pe_type,
            hidden_size = config.hidden_size,
            learn_pe = config.learn_pe,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, positions: torch.Tensor = None) -> torch.Tensor:
        # x: [B, C, P, p]
        x = self.linear(x) # x: [B, C, P, d]
        x += self.pos_enc(x=x, positions=positions) # x: [B, C, P, p]
        x = self.dropout(x) # x: [B, C, P, p]

        return x
