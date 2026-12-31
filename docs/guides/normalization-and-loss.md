# Normalization and loss

Series in one training run can differ in scale by orders of magnitude. These settings decide how much that affects what the model learns. Pipelines often fix them in code; here you can change one and keep the rest the same.

## Loss space

Inputs are normalized before they reach the model. The loss can then be computed in either of two spaces:

| `base.loss_space` | Loss compares | Effect |
|---|---|---|
| `norm` (default) | Model output with scaled targets | A series' scale does not affect its weight in training |
| `denorm` | Forecasts in original units with the raw targets | High-scale series dominate |

Converting back to original units before the loss multiplies each series' gradient by $b^p$, where $b$ is the scale it was divided by, such as its standard deviation, and $p$ is the degree of the loss (1 for MAE and quantile loss, 2 for MSE). [Scale-Invariant Training for Time Series Foundation Models](https://arxiv.org/abs/2610.07324) (ICLR 2027) derives this and measures its effect, and the [Scale-invariant training](../tutorials/scale_invariant_training.ipynb) tutorial shows it on small examples.

```bash
for space in norm denorm; do
  python experiments/train_model.py dataset=my_data model=patchtst base.loss_space=$space +experiment_name=loss_$space
done
```

Forecasts are returned in original units either way.

## Normalization window

Each time step is normalized with the mean and standard deviation of the steps up to and including it, so no future values are used. `norm_window_size` sets how far back those statistics look:

| `norm_window_size` | Statistics use |
|---|---|
| `N` | The last `N` steps |
| `-1` | All history so far |
| not set | The context length for transformers, all history for RNN, LSTM and CNN |

A short window follows recent changes in level. A long one is steadier. The window does not have to match the context the model reads.

```bash
for window in 24 96 -1; do
  python experiments/train_model.py dataset=my_data model=patchtst +model.norm_window_size=$window +experiment_name=window_$window
done
```

`base.scaler_type` sets the transform: `standard`, `revin` (adds a learned scale and shift) or `none`.

## Series weighting

| `base.loss_reduction` | Effect |
|---|---|
| `per_series` (default) | Averages within each series, then across series, so each counts once |
| `flat` | Averages over all windows together, so longer series count more |
