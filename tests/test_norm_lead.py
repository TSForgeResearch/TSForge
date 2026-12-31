"""Evaluation normalizes every context step over its whole trailing window, as training does: the
rows before the context reach the statistics (`norm_lead`), not the model."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from tsforge.dataloaders import factory as factory_module
from tsforge.dataloaders._forking_sequences import ForkingSequences
from tsforge.dataloaders.factory import DataLoaderFactory

CTX, H, P = 12, 4, 2
VAL, TEST = 6, 8
LENGTHS = {"long": 90, "partial": VAL + TEST + CTX + 5, "short": VAL + TEST + CTX - 3}


def _series(uid):
    return np.random.default_rng(len(uid)).normal(size=LENGTHS[uid]).cumsum().astype(np.float32) + 5


def _batch(tmp_path, split, window, fcd_eval=-1, stride=1, uids=tuple(LENGTHS), multivariate=False):
    path = tmp_path / "toy.csv"
    pd.concat([pd.DataFrame({"unique_id": u, "ds": pd.date_range("2020-01-01", periods=LENGTHS[u], freq="D"),
                             "y": _series(u), "available_mask": 1.0}) for u in uids]).to_csv(path, index=False)
    entry = dict(path=str(path), name="toy", horizon=H, context_len=CTX, val_size=VAL, test_size=TEST,
                 weight=1.0, hist_exog_cols=[], futr_exog_cols=[], stat_exog_cols=[], multivariate=multivariate)
    mcfg = SimpleNamespace(
        context_len=CTX, context_len_override=CTX, norm_window_size=window, scaler_type="standard",
        model_type="transformer", batch_size=8, valid_batch_size=8, batch_mixing_strategy="concat",
        drop_last=False, seed=0, weighted_batches=True, num_workers=0, fcd_samples=1, fcd_samples_eval=fcd_eval,
        patch_len=P, stride=stride, horizon_override=None, lazy_loading=False, max_cached_datasets=2,
        output_patch_len=None, val_strategy="exhaustive")
    loaders = DataLoaderFactory(mcfg, OmegaConf.create(dict(train=[entry], validation=[entry], test=[entry])))
    raw = next(iter(loaders._make_eval_dataloader([entry], split)))
    fork = ForkingSequences(context_len=CTX, fcd_samples=fcd_eval, patch_len=P, stride=stride,
                            norm_window_size=CTX if window is None else window, blocked=fcd_eval != -1)
    return raw, fork(raw, H, fcd_samples=fcd_eval)


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("stride", [1, P])
@pytest.mark.parametrize("window", [None, 5, 20, -1])
def test_every_context_step_uses_its_whole_window(tmp_path, split, stride, window):
    """Checked against the full series, which is what training computes its statistics on."""
    raw, batch = _batch(tmp_path, split, window, stride=stride)
    w = CTX if window is None else window
    n = batch["insample_y"].shape[1]
    for i, ids in enumerate(raw["channel_ids"]):
        y = _series(ids[0])
        end = len(y) - (TEST - (H - 1) if split == "val" else 0)      # val items run H - 1 rows into test
        seen = 0
        for t in range(n):
            step = end - H - (n - t)
            if step < 0 or batch["available_mask"][i, t, 0] == 0:
                continue
            values = y[0 if w == -1 else max(0, step - w + 1):step + 1].astype(np.float64)
            assert batch["insample_y"][i, t, 0, 0] == pytest.approx(y[step], abs=1e-4)
            assert batch["norm_stats"]["mean"][i, t, 0, 0] == pytest.approx(values.mean(), abs=1e-3)
            assert batch["norm_stats"]["stdev"][i, t, 0, 0] == pytest.approx(np.sqrt(values.var() + 1e-5), abs=1e-3)
            seen += 1
        assert seen >= CTX - 3


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("fcd_eval, stride", [(-1, 1), (-1, P), (1, 1)])
@pytest.mark.parametrize("multivariate", [False, True])
def test_windows_and_targets_do_not_change(tmp_path, monkeypatch, split, fcd_eval, stride, multivariate):
    kw = dict(split=split, window=None, fcd_eval=fcd_eval, stride=stride, multivariate=multivariate,
              uids=("long",) if multivariate else tuple(LENGTHS))
    raw, new = _batch(tmp_path, **kw)
    assert raw["norm_lead"] >= CTX - 1
    monkeypatch.setattr(factory_module, "history_rows", lambda mcfg, horizon: CTX)
    raw_old, old = _batch(tmp_path, **kw)
    assert raw_old["norm_lead"] == 0 and raw["channel_ids"] == raw_old["channel_ids"]
    assert new["n_fcds"] == old["n_fcds"] and torch.equal(new["outsample_mask"], old["outsample_mask"])
    scored = old["outsample_mask"] > 0
    assert torch.equal(new["outsample_y"][scored], old["outsample_y"][scored])
    real = old["available_mask"] > 0                    # what the model saw before, it still sees
    assert torch.equal(new["insample_y"][..., 0][real], old["insample_y"][..., 0][real])
    assert (new["available_mask"][real] == 1).all()
    if split == "val" and stride == 1:                  # test windows that begin before the split gain
        assert torch.equal(new["available_mask"], old["available_mask"])      # rows once left as padding
    assert not torch.allclose(new["norm_stats"]["mean"], old["norm_stats"]["mean"], atol=1e-2)


def test_history_rows():
    cfg = SimpleNamespace(context_len=CTX, stride=1)
    assert factory_module.history_rows(cfg, 1) == 2 * CTX
    cfg.norm_window_size = 5
    assert factory_module.history_rows(cfg, H) == CTX + 5 + H - 1
    cfg.norm_window_size = -1
    assert factory_module.history_rows(cfg, H) is None
    cfg.norm_window_size, cfg.model_type = None, "rnn"             # recurrent default: cumulative
    assert factory_module.history_rows(cfg, H) is None
