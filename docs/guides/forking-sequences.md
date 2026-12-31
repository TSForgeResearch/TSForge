# Forking-sequences

A forecaster can be trained on many **forecast creation dates** (FCDs) in each series. Window sampling encodes the history separately for every date. Forking-sequences encodes the series once and forecasts from every date in that pass.

<div class="pair" markdown>
<div markdown>
![Window sampling](../figures/window_sampling.gif)

Window sampling
</div>
<div markdown>
![Forking-sequences](../figures/forking_sequences.gif)

Forking-sequences
</div>
</div>

## Settings

These live in `configs/base/default.yaml`.

| Setting | Values |
|---|---|
| `fcd_samples` | `1` for window sampling, more than 1 for forking-sequences |
| `fcd_samples_eval` | `null` evaluates in blocks shaped like training. `-1` encodes the whole series at once, which is faster but gives later windows more history than in training |
| `fcd_samples_val` | `null` validates on every date. A number validates on one fixed block of that many dates |
| `fcd_sampler` | `heterogeneous` or `homogeneous` |

To compare the two training schemes:

```bash
python experiments/train_model.py dataset=my_data model=patchtst base.fcd_samples=1  +experiment_name=window_sampling
python experiments/train_model.py dataset=my_data model=patchtst base.fcd_samples=10 +experiment_name=forking_sequences
```

The [Forking-sequences](../tutorials/forking_sequences.ipynb) tutorial runs this comparison on a small example.

## Choosing dates

- **`heterogeneous`** draws a different start for each series. A start is more likely when more of the values to predict are real, and is never drawn when none are, unless the series has no other start. Short histories are padded.
- **`homogeneous`** uses the same start for every series in the batch, and does not check for padding or gaps.

## References

- Wen, Torkkola, Narayanaswamy and Madeka. [A Multi-Horizon Quantile Recurrent Forecaster](https://arxiv.org/abs/1711.11053).
- Potosnak et al. [Forking-Sequences: Statistically and Computationally Efficient Multi-Horizon Forecasting with Reduced Volatility](https://openreview.net/forum?id=dXdycy7WCX). TMLR, 2026.
