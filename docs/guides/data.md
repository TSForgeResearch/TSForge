# Data

[Getting started](../getting-started.md#add-your-data) covers the file format and dataset configs. This page covers how series become batches.

## Univariate and multivariate

The `multivariate` flag in a dataset's source config decides how its series are read.

| `multivariate` | One training item | Alignment |
|---|---|---|
| `false` | One series, at its own length | None. Shorter series are left-padded |
| `true` | All channels together | Channels share the same dates |

The two kinds are never mixed within a batch.

## Mixing datasets

Every item in a batch shares a horizon, so datasets are grouped by horizon. Setting `horizon_override` puts them all in one group. `base.batch_mixing_strategy` controls the order:

| Strategy | Behavior |
|---|---|
| `concat` | Pools the datasets in each horizon group by `weight`, then shuffles |
| `round_robin` | Takes one batch from each horizon group in turn |
| `random_source` | Draws a random dataset by `weight`, then a random series from it, for every item |

With `concat` and `round_robin`, a dataset's share of training also depends on its size and on which datasets have the same horizon. With `random_source` it depends only on `weight`, so models that group datasets by horizon and models that use `horizon_override` train on the same mix.

Set `base.weighted_batches=false` to ignore the weights when building batches.

## Large datasets

`write_sharded_dataset` splits a dataset into Parquet files by time. Neighboring training shards overlap by the context length, so no window needs two files.

```python
from tsforge.dataloaders.ts_sharding import write_sharded_dataset

write_sharded_dataset(
    df=df,                # long format, must include available_mask
    out_dir="data/sharded/my_data",
    val_size=240,
    test_size=240,
    context_length=96,
    shard_size=5_000,     # training timesteps per file
)
```

Then set `sharded_dir: data/sharded/my_data` in the source config in place of `path`.
