---
title: TSForge
hide: [navigation, toc]
---

<div class="hero" markdown>
<div markdown>

# Time-series forecasting, studied <em>one component at a time</em>

Most forecasting codebases benchmark whole models. TSForge benchmarks their components: vary one stage of the pipeline, hold the rest fixed, and trace each result back to its cause.

[Get started](getting-started.md){ .md-button .md-button--primary }
[Tutorials](tutorials/forking_sequences.ipynb){ .md-button }

</div>
<div markdown>
![TSForge](figures/TSForge_logo.png)
</div>
</div>

![TSForge pipeline: data, architecture and training stages, each with swappable components](figures/TSForge_motivation_light.png#only-light)
![TSForge pipeline: data, architecture and training stages, each with swappable components](figures/TSForge_motivation_dark.png#only-dark)

## What you can do

<div class="grid cards" markdown>

- **[Swap components](guides/components.md)**

    Choose the tokenizer, input layer, encoder and output layer from a YAML file.

- **[Train with forking-sequences](guides/forking-sequences.md)**

    Learn from many forecast dates in one encoder pass, or switch to window sampling with one parameter.

- **[Control the scale of training](guides/normalization-and-loss.md)**

    Choose where the loss is computed and how much history normalization uses.

- **[Measure forecast stability](guides/evaluation.md#stability)**

    See how much forecasts change between runs, and how much of that change was wasted.

- **[Ensemble overlapping forecasts](guides/ensembling.md)**

    Reduce volatility without retraining, including for pretrained models.

- **[Mix and scale up datasets](guides/data.md)**

    Train on datasets with different horizons and lengths in one run, and shard data that does not fit in memory.

</div>

## Research

**Forking-Sequences: Statistically and Computationally Efficient Multi-Horizon Forecasting with Reduced Volatility.** Willa Potosnak, Malcolm Wolff, Mengfei Cao, Ruijun Ma, Tatiana Konstantinova, Dmitry Efimov, Michael W. Mahoney, Boris Oreshkin, Kin G. Olivares. *Transactions on Machine Learning Research*, 2026. [Read the paper](https://openreview.net/forum?id=dXdycy7WCX)

**Scale-Invariant Training for Time Series Foundation Models.** Ignacy Stepka, Willa Potosnak, Kin G. Olivares, Artur Dubrawski. *International Conference on Learning Representations*, 2027. [Read the paper](https://arxiv.org/abs/2610.07324)
