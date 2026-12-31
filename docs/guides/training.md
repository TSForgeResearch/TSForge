# Training

`experiments/train_model.py` handles training and testing from the configs. The same steps are available in Python:

```python
import torch
from tsforge.common.train import train, eval_test
from tsforge.dataloaders.factory import DataLoaderFactory
from tsforge.models.transformer import Transformer

factory = DataLoaderFactory(mcfg, dcfg)
model = Transformer(mcfg)

train(
    model,
    mcfg,
    train_loader=factory.train_dataloader(),
    val_loaders=factory.val_dataloaders(),
    device=torch.device("cuda"),
)
results = eval_test(model, factory)
```

## Loss

| `base.loss` | Forecast |
|---|---|
| `quantile` | The levels in `base.quantiles` |
| `mae`, `mse`, `huber` | A single value |

Padded and missing values are left out of every loss. By default each series counts equally; `base.loss_reduction=flat` weights series by how many windows they have instead.

## Validation

| `base.val_strategy` | Each check uses |
|---|---|
| `exhaustive` | Every validation dataset |
| `random_datasets` | `val_max_datasets` datasets chosen at random |
| `stratified` | One random dataset per horizon |

Testing always uses every dataset.

## Multiple GPUs

Call `train_distributed` from your own script and launch it with `torchrun`:

```bash
torchrun --nproc_per_node=4 train_script.py
```

Or start the processes from Python on a single machine:

```python
from tsforge.common.train import train_distributed

train_distributed(model, mcfg, factory, use_spawn=True, world_size=4)
```

Each GPU trains on a different part of the data. Run `eval_test` after distributed training has finished; it uses one GPU.
