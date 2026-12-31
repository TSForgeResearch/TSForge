# Losses and metrics

## Training losses

Set the loss with `base.loss`: `quantile`, `mae`, `mse` or `huber`. Set where it is computed with `base.loss_space`; the [Scale-invariant training](../tutorials/scale_invariant_training.ipynb) tutorial shows why that matters.

::: tsforge.metrics.torch_losses.get_loss

::: tsforge.metrics.torch_losses.LossFunction

::: tsforge.common._base_model.NormSpaceLoss

::: tsforge.common._base_model.DenormSpaceLoss

## Accuracy

```python
from tsforge.metrics.eval_losses import mae, mase, crps, wql
```

::: tsforge.metrics.eval_losses.mae

::: tsforge.metrics.eval_losses.mse

::: tsforge.metrics.eval_losses.rmse

::: tsforge.metrics.eval_losses.mape

::: tsforge.metrics.eval_losses.smape

::: tsforge.metrics.eval_losses.mase

::: tsforge.metrics.eval_losses.quantile_loss

::: tsforge.metrics.eval_losses.crps

::: tsforge.metrics.eval_losses.wql

## Calibration

::: tsforge.metrics.eval_losses.coverage

::: tsforge.metrics.calibration_metrics.ace

## Stability

```python
from tsforge.metrics.stability_metrics import excess_volatility, forecast_percentage_change
```

::: tsforge.metrics.stability_metrics.excess_volatility

::: tsforge.metrics.stability_metrics.forecast_percentage_change
