# Components

A model config in `configs/model/` picks one option per stage. Set a stage to `none` to skip it.

```yaml
model_type: transformer
tokenizer: fixed_patch
input_layer: linear_proj
encoder: patchtst
decoder: none
output_layer: linear_proj
```

| Stage | Options | Main settings |
|---|---|---|
| `tokenizer` | `fixed_patch`, `none` | `patch_len`, `stride` |
| `input_layer` | `linear_proj`, `none` | `pe_type`, `learn_pe`, `dropout` |
| `encoder` | `patchtst`, `rnn`, `lstm`, `cnn`, `none` | see below |
| `decoder` | `none` | |
| `output_layer` | `linear_proj`, `none` | |

`base.scaler_type` sets the normalization: `standard`, `revin` or `none`.

## Encoders

| `encoder` | `model_type` | Main settings |
|---|---|---|
| `patchtst` | `transformer` | `n_layers`, `n_heads`, `hidden_size` |
| `rnn`, `lstm` | `rnn` | `n_layers`, `hidden_size`, `dropout`. Needs `input_layer: linear_proj` |
| `cnn` | `cnn` | `hidden_size`, `kernel_size`, `dilations`, `dropout` |

The `patchtst` encoder can also mix information across channels inside attention (MICA). Turn it on with `mica_mixer_type`: `betas`, `mlp` or `mlp_query`. See `configs/model/patchtstmica.yaml`.

## Add your own

Each stage has a small factory, such as `tsforge/encoders/_base_encoder.py`. Write the module, add a branch for its name there, and refer to that name in your model config.
