# Add your own

You can add a component to an existing model, or a whole new architecture. Either way, the data, normalization, loss, training and testing stay the same, so the comparison is fair.

## Add an encoder

This adds a GRU to the recurrent model. Create `tsforge/encoders/gru_encoder.py`:

```python
import torch.nn as nn


class GRUEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gru = nn.GRU(config.hidden_size, config.hidden_size, config.n_layers, batch_first=True)

    def forward(self, inputs_embeds, **kwargs):  # [B * C, time, hidden_size]
        out, _ = self.gru(inputs_embeds)
        return out                               # same shape
```

Add a branch to `get_encoder` in `tsforge/encoders/_base_encoder.py`:

```python
        elif config.encoder == "gru":
            from .gru_encoder import GRUEncoder
            return GRUEncoder(config)
```

Create its config in `configs/model/gru.yaml`. The file name is what you pass as `model=`, and `encoder` is the name you registered:

```yaml
model_type: rnn          # the base architecture
tokenizer: none
input_layer: linear_proj
encoder: gru             # your new encoder
decoder: none
output_layer: linear_proj

pe_type: sincos
learn_pe: false
hidden_size: 256
n_layers: 4
patch_len: 1
stride: 1
dropout: 0.1
head_dropout: 0.0
```

Then compare it with the LSTM, whose config differs only in `encoder`:

```bash
python experiments/train_model.py dataset=my_data model=lstm +experiment_name=lstm
python experiments/train_model.py dataset=my_data model=gru  +experiment_name=gru
```

The other stages work the same way: write the module, then add its name to the stage's `_base_*.py` file.

!!! warning "Encoders must be causal"
    Each output may depend only on the current and earlier steps. Forking-sequences forecasts from many dates in one pass, so a bidirectional encoder would let earlier forecasts see the future.

## Add a base architecture

Models such as `Transformer` and `RNN` are subclasses of [`BaseModel`](../api/models.md#base-class). To add one, build the layers and write `forward`. This linear model goes in `tsforge/models/my_linear.py`:

```python
import torch.nn as nn

from ..common._base_model import BaseModel


class MyLinear(BaseModel):
    WINDOWED_CONTEXT = True  # reads a fixed context, so normalize over the same window

    def __init__(self, config):
        super().__init__(config)
        self.context_len, self.stride = config.context_len, config.stride
        self.outputs = self.loss_fn.outputsize_multiplier  # one per quantile
        self.linear = nn.Linear(config.context_len, config.horizon * self.outputs)

    def forward(self, batch):
        y = batch["insample_y"][..., 0]                       # [B, time, C]
        windows = y.unfold(1, self.context_len, self.stride)  # [B, T, C, L]
        out = self.linear(windows)                            # [B, T, C, H * Q]
        return out.unflatten(-1, (-1, self.outputs)).transpose(2, 3)  # [B, T, H, C, Q]
```

Import it in `experiments/train_model.py` and add it to `MODEL_TYPES`:

```python
    "my_linear": MyLinear,
```

Create its config in `configs/model/my_linear.yaml`:

```yaml
model_type: my_linear  # the name in MODEL_TYPES
patch_len: 1
stride: 1
```

Then run it:

```bash
python experiments/train_model.py dataset=my_data model=my_linear +experiment_name=my_linear
```

This example skips the stages to stay short. To build one with a swappable tokenizer, encoder and output layer, start from `tsforge/models/rnn.py`.

## How the configs fit together

Each run combines three YAML files:

| File | Sets | Chosen with |
|---|---|---|
| `configs/model/<name>.yaml` | Architecture and components | `model=<name>` |
| `configs/dataset/<name>.yaml` | Datasets, horizon and context length. See [Getting started](../getting-started.md#add-your-data) | `dataset=<name>` |
| `configs/base/default.yaml` | Training, loss and normalization | Used by default. `base=<name>` picks another file |

Your code receives the model and base settings as one `config`. To add a setting, put it in your model's YAML, such as `kernel_size: 5`, and read it as `config.kernel_size`. To change one for a single run, use the command line, for example `model.n_layers=2` or `base.max_steps=1000`.
