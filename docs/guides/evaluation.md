# Evaluation

Metrics take numpy arrays. `B` is series, `T` forecast creation dates, `H` horizon steps, `C` channels and `Q` quantiles. All accept an optional `mask`, where 1 means observed.

## Accuracy

```python
from tsforge.metrics.eval_losses import mae, crps

mae(preds=median, targets=y)                                   # [B, T, H, C]
crps(preds=y_hat, targets=y, quantiles=quantiles, scale=True)  # [B, T, H, C, Q]
```

| Forecast | Metrics |
|---|---|
| Point | `mae`, `mse`, `rmse`, `mape`, `smape`, `mase` |
| Quantile | `quantile_loss`, `crps`, `wql`, `coverage` |
| Calibration | `ace`, in `tsforge.metrics.calibration_metrics` |

## Stability

A forecaster that runs often predicts the same date many times. These metrics measure how those predictions change. Lower is better.

```python
from tsforge.metrics.stability_metrics import excess_volatility, forecast_percentage_change

excess_volatility(targets=y, preds=y_hat, quantiles=quantiles, stride=1)
forecast_percentage_change(preds=median, stride=1)
```

**Excess volatility** is the cost of revising a forecast beyond the accuracy the revision gained. **sFPC** is the average percentage change between consecutive forecasts, and needs no actual values, so it also works on live forecasts.

`stride` is the number of steps between forecast creation dates. It must be smaller than the horizon, or no date is forecasted twice.

| | |
|---|---|
| ![A revision toward the actual value](../figures/zero-penalty__improving_revision.png) | The revision moves toward the actual value: no penalty |
| ![A revision past the actual value](../figures/overshoot-revision_penalty.png) | The revision overshoots: partial penalty |
| ![A revision away from the actual value](../figures/maximum-penalty__degrading_revision.png) | The revision moves away from the actual value: largest penalty |

The [forecast volatility tutorial](../tutorials/forecast_volatility.ipynb) works through both metrics.
