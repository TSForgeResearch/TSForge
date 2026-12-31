# Ensembling

Forecasts made on different dates overlap, so each target date has several predictions. Combining them makes forecasts more stable. It needs no retraining, and it only uses forecasts already made at the time, so it works in production.

```python
from tsforge.common.ensembling import Ensembler

ensembler = Ensembler(ensemble_method="ewm", stride=1, alpha=0.5)
stable = ensembler.ensemble(y_hat)  # [B, T, H, C, Q] in and out
```

| `ensemble_method` | Behavior |
|---|---|
| `mean` | Weights all available forecasts equally |
| `median` | Takes their median, which resists outliers |
| `ewm` | Weights the forecast from `k` dates back by `(1 - alpha)**k` |
| `identity` | Returns the input unchanged |

`window_size` limits the pool to the most recent forecasts. Pass `mask` to `ensemble` to leave out missing forecasts, which stay `NaN` in the output.

Averaging more forecasts removes more volatility, but older ones may be less accurate. The [forecast ensembling tutorial](../tutorials/forecast_ensembling.ipynb) shows the trade-off, and [this notebook](https://github.com/TSForgeResearch/TSForge/blob/main/notebooks/tsfm_ensembling_demo.ipynb) applies it to Chronos-2 and TimesFM 2.5.
