import torch
import torch.nn as nn


class LinearProjectionLayer(nn.Module):
    """
    Projects each forecast date's features to the whole horizon (`output_layer: linear_proj`).

    Maps [B, C, T, patches, hidden_size] to [B, C, T, H * outputs], with one output per
    quantile. All channels share the same weights.

    Parameters
    ----------
    config : object
        Uses `horizon` and `head_dropout`.
    """
    def __init__(self, config):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        proj_len = getattr(config, 'output_patch_len', None) or config.horizon
        self.linear  = nn.Linear(config.nf, proj_len * config.c_out)
        self.dropout = nn.Dropout(config.head_dropout)

    def forward(self, x) -> torch.Tensor:
        # x: [B, C, T, P, d_model]
        x = self.flatten(x)   # [B, C, T, P*d_model]
        x = self.linear(x)    # [B, C, T, H*c_out]
        x = self.dropout(x)
        return x


class LinearProjectionLayerMultivariate(nn.Module):
    """
    Per-channel linear projection.
    Each channel has its own linear layer and dropout — more expressive
    but scales linearly with number of channels.
    Requires fixed number of channels at init time.
    """
    def __init__(self, config):
        super().__init__()
        n_vars = config.n_vars

        proj_len = getattr(config, 'output_patch_len', None) or config.horizon
        self.flattens = nn.ModuleList([nn.Flatten(start_dim=-2) for _ in range(n_vars)])
        self.linears  = nn.ModuleList([nn.Linear(config.nf, proj_len * config.c_out) for _ in range(n_vars)])
        self.dropouts = nn.ModuleList([nn.Dropout(config.head_dropout) for _ in range(n_vars)])

    def forward(self, x, n_channels) -> torch.Tensor:
        # x: [B, C, T, P, d_model]
        x_out = []
        for i in range(n_channels):
            z = self.flattens[i](x[:, i])   # [B, T, P*d_model]
            z = self.linears[i](z)           # [B, T, H*c_out]
            z = self.dropouts[i](z)
            x_out.append(z)
        return torch.stack(x_out, dim=1)    # [B, C, T, H*c_out]