# Core

Load data, train and test from Python. `experiments/train_model.py` uses the same functions, and the [Training guide](../guides/training.md) shows them together.

```python
from tsforge.dataloaders.factory import DataLoaderFactory
from tsforge.common.train import train, train_distributed, eval_test
```

## Data

::: tsforge.dataloaders.factory.DataLoaderFactory
    options:
      members: [train_dataloader, val_dataloaders, test_dataloaders]

::: tsforge.dataloaders.ts_sharding.write_sharded_dataset

## Training and testing

::: tsforge.common.train.train

::: tsforge.common.train.train_distributed

::: tsforge.common.train.eval_test
