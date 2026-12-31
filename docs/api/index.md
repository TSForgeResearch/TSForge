# API reference

| Page | Contents |
|---|---|
| [Core](core.md) | Loading data, training and testing |
| [Models](models.md) | Transformer, RNN, CNN and their base class |
| [Components](components.md) | The parts that make up a model, plus normalization and forecast date sampling |
| [Losses and metrics](losses-metrics.md) | Training losses, and accuracy, calibration and stability metrics |
| [Ensembling](ensembling.md) | Combining overlapping forecasts |

To write your own component or model, see [Add your own](../guides/add-your-own.md).

## Shapes

| Symbol | Meaning |
|---|---|
| `B` | Series in the batch |
| `C` | Channels, 1 for univariate data |
| `T` | Forecast dates |
| `L` | Context length |
| `H` | Horizon |
| `Q` | Quantile levels |
