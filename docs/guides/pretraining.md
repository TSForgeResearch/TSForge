# Pretraining a foundation model

A time series foundation model is trained on many datasets, then used on data it has not seen. In TSForge that is a normal training run with a longer dataset list, so every [component](components.md) and setting stays available to compare.

You set it up with three kinds of YAML file:

| File | Contents |
|---|---|
| `configs/dataset/sources/<dataset>.yaml` | One dataset. Write one file for each |
| `configs/dataset/pretrain.yaml` | Which datasets to train, validate and test on |
| `configs/base/pretrain.yaml` | Training settings |

## Choose the datasets

Describe each dataset in its own source file, such as `configs/dataset/sources/electricity.yaml`. [Getting started](../getting-started.md#add-your-data) covers the data format:

```yaml
name: electricity        # must be unique
path: data/electricity.csv
horizon: 24
context_len: 96
val_size: 72
test_size: 72
weight: 1.0              # how often it is sampled
multivariate: false
hist_exog_cols: []
futr_exog_cols: []
stat_exog_cols: []
```

Then list the datasets in `configs/dataset/pretrain.yaml`. Keep the datasets you want to test zero-shot out of `train` and `validation`:

```yaml
horizon_override: 24
context_len_override: 96
n_channels: 1
train:
  - ${load:configs/dataset/sources/electricity.yaml}
  - ${load:configs/dataset/sources/traffic.yaml}
validation:
  - ${load:configs/dataset/sources/electricity.yaml}
  - ${load:configs/dataset/sources/traffic.yaml}
test:
  - ${load:configs/dataset/sources/solar.yaml}  # not trained on
```

- **`horizon_override` and `context_len_override`** give every dataset the same horizon and context.
- **`weight`**, in the source files, sets each dataset's share of the batches. With equal weights, each dataset fills the same share of the batches, whatever its size.

!!! warning "Check for overlap"
    Public collections often contain the same series under different names. If a test dataset also appears in the training data, the result is not zero-shot.

## Choose the settings

Put the training settings in `configs/base/pretrain.yaml`. It starts from the defaults and changes only what you list:

```yaml
defaults:
  - default
  - _self_

max_steps: 200000
batch_size: 256
learning_rate: 1e-4
loss_space: norm
fcd_samples: 10

val_check_interval: 2000
val_strategy: random_datasets
val_max_datasets: 20
fcd_samples_val: 10
early_stopping_patience: 50

checkpoint_step: 20000
```

These numbers are a starting point, not tuned values. Some settings matter more with many datasets than with one:

| Setting | Suggestion | Why |
|---|---|---|
| `loss_space` | `norm` | Otherwise datasets with large values dominate training. See the [tutorial](../tutorials/scale_invariant_training.ipynb) |
| `fcd_samples` | More than 1 | Learns from more forecast dates for little extra time. See the [tutorial](../tutorials/forking_sequences.ipynb) |
| `max_cached_datasets` | As many as fit in memory | With `lazy_loading`, the rest are loaded from disk when needed |
| `val_strategy` | `random_datasets` | Validates on `val_max_datasets` datasets, chosen once per run, instead of all of them |
| `fcd_samples_val` | Up to `fcd_samples` | Validates on one block of dates per series instead of every date |
| `early_stopping_patience` | Higher than the default 10 | Validation loss is noisier over long runs |
| `checkpoint_step` | Often enough to recover | Saves the weights every this many steps |

The model comes from `configs/model/`, for example `patchtst.yaml`. To pretrain your own, see [Add your own](add-your-own.md).

## Train

```bash
python experiments/train_model.py dataset=pretrain base=pretrain model=patchtst +experiment_name=pretrain
```

For more than one GPU, see [Multiple GPUs](training.md#multiple-gpus).

## Test zero-shot

The run finishes by forecasting the `test` datasets and saving the results to `outputs/pretrain/preds.pkl`. Those datasets were never trained on, so the forecasts are zero-shot. This uses the final weights. To test the ones with the lowest validation loss instead:

```python
from tsforge.common.train import eval_test
from tsforge.dataloaders.factory import DataLoaderFactory
from tsforge.models.transformer import Transformer

factory = DataLoaderFactory(mcfg, dcfg)
model = Transformer(mcfg)
Transformer.load_weights("outputs/pretrain/checkpoints/best.pt", model)
model.setup_inference(mcfg)
results = eval_test(model, factory)
```

`mcfg` and `dcfg` are the configs that `experiments/train_model.py` builds. [Evaluation](evaluation.md) covers the metrics.

## Fine-tune

Load the pretrained weights before training on the new dataset. Use the same model settings, context length and horizon, and usually a lower learning rate:

```python
from tsforge.common.train import train

mcfg.learning_rate = 1e-5
mcfg.checkpoint_dir = "outputs/finetune/checkpoints"

model = Transformer(mcfg)
Transformer.load_weights("outputs/pretrain/checkpoints/best.pt", model)
train(model, mcfg, train_loader=factory.train_dataloader(), val_loaders=factory.val_dataloaders())
```

Here `factory` is built from the new dataset's config. `resume` is different: it continues the same run, with its optimizer and step count.
