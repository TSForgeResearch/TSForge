import torch
import torch.nn as nn


class LSTMEncoder(nn.Module):
    """
    Recurrent encoder (`encoder: lstm`).

    Maps [B * C, time, hidden_size] to the same shape. Each output depends only on that step
    and earlier ones.

    Parameters
    ----------
    config : object
        Uses `hidden_size`, `n_layers` and `dropout`.
    """
    def __init__(self, config):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size = config.hidden_size,
            hidden_size = config.hidden_size,
            num_layers = config.n_layers,
            batch_first = True,
            dropout = config.dropout if config.n_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        inputs_embeds:  torch.Tensor,
        **kwargs,
    ):

        out, _ = self.lstm(inputs_embeds)   # [B*C, S, hidden_size]
        out = self.dropout(out)

        return out