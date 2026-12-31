# Getting started

## Install

TSForge uses Python 3.11.

```bash
git clone https://github.com/TSForgeResearch/TSForge.git
cd TSForge
pip install -r requirements.txt
pip install -e .
```

## Add your data

Data is a CSV or Parquet file in long format, one row per series and timestamp:

| Column | Meaning |
|---|---|
| `unique_id` | Series identifier |
| `ds` | Timestamp |
| `y` | Value to forecast |
| `available_mask` | Optional. 1 = observed, 0 = missing. Defaults to 1 everywhere |

Describe the file in `configs/dataset/sources/my_data.yaml`. The last `test_size` steps of each series are the test set, and the `val_size` steps before them are the validation set.

```yaml
name: my_data
path: data/my_data.csv
horizon: 24
context_len: 96
val_size: 240
test_size: 240
weight: 1.0
multivariate: false
hist_exog_cols: []
futr_exog_cols: []
stat_exog_cols: []
```

Then say how to use it in `configs/dataset/my_data.yaml`. Each split takes a list, so you can train on several datasets at once.

```yaml
horizon_override: 24
context_len_override: 96
n_channels: 1
train:
  - ${load:configs/dataset/sources/my_data.yaml}
validation:
  - ${load:configs/dataset/sources/my_data.yaml}
test:
  - ${load:configs/dataset/sources/my_data.yaml}
```

!!! note
    The dataset configs that ship with the repo point to local paths. Set `path` to your own copy before using one.

## Run an experiment

```bash
python experiments/train_model.py dataset=my_data model=patchtst +experiment_name=patchtst
```

Configuration uses [Hydra](https://hydra.cc), so any setting can be changed on the command line, for example `base.max_steps=1000` or `model.n_layers=2`. The defaults run only 50 steps, enough to check the setup but not to train a useful model.

## Compare components

Change one thing and keep the rest:

```bash
for model in patchtst rnn lstm cnn; do
  python experiments/train_model.py dataset=my_data model=$model +experiment_name=$model
done
```

## Read the results

Each run writes checkpoints and `preds.pkl` to `outputs/<experiment_name>/`. For univariate data, forecasts are stored per dataset and series:

```python
import pickle

with open("outputs/patchtst/preds.pkl", "rb") as f:
    results = pickle.load(f)

series = results["my_data"]["series_id"]  # a unique_id from your data
series["preds"]           # [forecast dates, horizon, quantiles]
series["targets"]         # [forecast dates, horizon]
series["outsample_mask"]  # [forecast dates, horizon], 1 = observed
```
