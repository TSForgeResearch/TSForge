<p align="center">
  <img src="figures/TSForge_logo.png" width="240" alt="TSForge"/>
</p>

<p align="center">
  <em>Forge time-series forecasting architectures through controlled, component-level studies.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11-7f77d4.svg" alt="Python 3.11"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-7f77d4.svg" alt="MIT license"/></a>
  <a href="https://openreview.net/forum?id=dXdycy7WCX"><img src="https://img.shields.io/badge/Forking--Sequences-TMLR%202026-7f77d4.svg" alt="Forking-Sequences, TMLR 2026"/></a>
  <a href="https://arxiv.org/abs/2610.07324"><img src="https://img.shields.io/badge/Scale--Invariant%20Training-ICLR%202027-7f77d4.svg" alt="Scale-Invariant Training, ICLR 2027"/></a>
</p>

<p align="center">
  <a href="https://tsforgeresearch.github.io/TSForge/"><b>Documentation</b></a> •
  <a href="#quick-start">Quick start</a> •
  <a href="#tutorials">Tutorials</a> •
  <a href="#citation">Citation</a>
</p>

**Most forecasting codebases benchmark whole models. TSForge benchmarks their components.** Every stage of the pipeline, from sampling to encoder to loss, is a config choice. Vary one, hold the rest fixed, and trace each result back to its cause.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/TSForge_motivation_dark.png"/>
    <img src="figures/TSForge_motivation_light.png" width="100%" alt="TSForge pipeline: data, architecture and training stages, each with swappable components"/>
  </picture>
</p>

## Highlights

- **Modular architectures.** Swap the tokenizer, input layer, encoder, decoder and output layer from a YAML file.
- **[Forking-sequences](tutorials/forking_sequences.ipynb).** Train on many forecast creation dates in one encoder pass, or switch to window sampling with one parameter.
- **[Scale-invariant training](tutorials/scale_invariant_training.ipynb).** Compute the loss on scaled or original values, and see how much the scale of your data drives training.
- **Forecast stability.** Measure how much forecasts change between runs with excess volatility and sFPC, and reduce it by ensembling overlapping forecasts.
- **Multi-dataset training.** Mix datasets with different horizons, weights and lengths in a single run.
- **Scale.** Multi-GPU training with DDP, and sharded datasets for data that does not fit in memory.

## Choices you can control

Forecasting pipelines often fix these choices in code and leave them out of papers. In TSForge each one is a setting, so you can test what it does to your results.

| Choice | Setting | Options |
|---|---|---|
| Where the loss is computed | `loss_space` | Scaled values (`norm`) or original units (`denorm`) |
| How much history normalization uses | `norm_window_size` | The last N steps, or all history so far |
| How series are weighted in the loss | `loss_reduction` | Equally, or by number of windows |
| Forecast dates per series in training | `fcd_samples` | One (window sampling) or many (forking-sequences) |
| How those dates are drawn | `fcd_sampler` | Per series, or shared across the batch |
| How datasets are mixed | `batch_mixing_strategy` | Pooled by weight, in turn by horizon, or a random dataset per item |

See [Normalization and loss](https://tsforgeresearch.github.io/TSForge/guides/normalization-and-loss/) for the first three and [Forking-sequences](https://tsforgeresearch.github.io/TSForge/guides/forking-sequences/) for the next two.

## Quick start

```bash
git clone https://github.com/TSForgeResearch/TSForge.git
cd TSForge
pip install -r requirements.txt
pip install -e .
```

[Describe your dataset](https://tsforgeresearch.github.io/TSForge/getting-started/) in a short YAML file, then compare encoders with everything else held fixed:

```bash
for model in patchtst rnn lstm cnn; do
  python experiments/train_model.py dataset=my_data model=$model +experiment_name=$model
done
```

Each run saves its checkpoints and test forecasts to `outputs/<experiment_name>/`.

## Tutorials

| Notebook | What it covers |
|---|---|
| [Forking-sequences](tutorials/forking_sequences.ipynb) | Training on many forecast dates per encoder pass, compared with window sampling on cost, accuracy and stability |
| [Scale-invariant training](tutorials/scale_invariant_training.ipynb) | How the space the loss is computed in decides which series a model learns from |
| [Forecast volatility](tutorials/forecast_volatility.ipynb) | Two forecasters with the same accuracy and very different stability, and the metrics that tell them apart |
| [Forecast ensembling](tutorials/forecast_ensembling.ipynb) | Combining overlapping forecasts to reduce volatility, and the trade-off with accuracy |
| [Ensembling foundation models](notebooks/tsfm_ensembling_demo.ipynb) | The same idea applied zero-shot to Chronos-2 and TimesFM 2.5 |

## Citation

```bibtex
@misc{potosnak2026tsforge,
  title  = {TSForge},
  author = {Potosnak, Willa and Dubrawski, Artur},
  year   = {2026},
  url    = {https://github.com/TSForgeResearch/TSForge}
}

@article{potosnak2026forkingsequences,
  title   = {Forking-Sequences: Statistically and Computationally Efficient Multi-Horizon Forecasting with Reduced Volatility},
  author  = {Potosnak, Willa and Wolff, Malcolm and Cao, Mengfei and Ma, Ruijun and Konstantinova, Tatiana and Efimov, Dmitry and Mahoney, Michael W. and Oreshkin, Boris and Olivares, Kin G.},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=dXdycy7WCX}
}

@inproceedings{stepka2027scaleinvariant,
  title     = {Scale-Invariant Training for Time Series Foundation Models},
  author    = {Stepka, Ignacy and Potosnak, Willa and Olivares, Kin G. and Dubrawski, Artur},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.07324}
}
```

TSForge was inspired by [NeuralForecast](https://github.com/Nixtla/neuralforecast) and [MOMENT](https://github.com/moment-timeseries-foundation-model/moment).

## License

[MIT](LICENSE). Copyright (c) 2024 Auton Lab, Carnegie Mellon University.
