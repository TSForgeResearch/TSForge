"""Training in two processes (CPU, gloo), launched like torchrun and with `use_spawn`."""
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from tsforge.common.train import eval_test, train_distributed
from tsforge.dataloaders.factory import DataLoaderFactory
from tsforge.models.transformer import Transformer

ROOT = str(Path(__file__).resolve().parent.parent)
CONFIGS = Path(ROOT) / "configs"


def _build(tmp):
    entries = []
    for name, n in (("a", 3), ("b", 9)):
        path = tmp / f"{name}.csv"
        if not path.exists():
            pd.concat([pd.DataFrame({"unique_id": f"{name}{i}", "ds": pd.date_range("2020-01-01", periods=60),
                                     "y": np.sin(np.arange(60.0) + i)}) for i in range(n)]).to_csv(path, index=False)
        entries.append(dict(path=str(path), name=name, horizon=4, context_len=8, val_size=8, test_size=8, weight=1.0,
                            hist_exog_cols=[], futr_exog_cols=[], stat_exog_cols=[], multivariate=False))
    overrides = dict(
        context_len=8, context_len_override=8, horizon=4, horizon_override=4, n_channels=1, batch_size=4,
        valid_batch_size=4, num_workers=0, batch_mixing_strategy="random_source", drop_last=False,
        weighted_batches=True, lazy_loading=True, max_cached_datasets=2, val_strategy="exhaustive",
        max_steps=4, val_check_interval=2, checkpoint_step=2, checkpoint_dir=str(tmp / "ckpt"))
    small = dict(d_model=16, hidden_size=16, linear_hidden_size=32, n_layers=1, n_heads=2, d_k=8, d_v=8, patch_len=2)
    cfg = OmegaConf.merge(OmegaConf.load(CONFIGS / "base/default.yaml"), OmegaConf.load(CONFIGS / "model/patchtst.yaml"),
                          overrides, small)
    torch.manual_seed(0)
    model = Transformer(cfg)
    data = OmegaConf.create(dict(train=entries, validation=entries, test=entries))
    return cfg, DataLoaderFactory(cfg, data), model


def _weights(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _process(rank, tmp, port):
    """One process of a torchrun launch, recording what it reads and writes."""
    os.environ.update(LOCAL_RANK=str(rank), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=port)
    cfg, factory, model = _build(tmp)
    saved, save = [], torch.save

    def recording_save(obj, f, *args, **kwargs):
        saved.append(Path(getattr(f, "name", f)).name.replace(".tmp", ""))
        return save(obj, f, *args, **kwargs)

    torch.save = recording_save
    train_distributed(model, cfg, factory, backend="gloo")
    assert (tmp / "ckpt" / "final.pt").exists()
    torch.save = save
    losses = [loss for _, loss in model.train_losses]
    save(_weights(model), tmp / f"weights{rank}.pt")
    (tmp / f"log{rank}.json").write_text(json.dumps(dict(saved=saved, losses=losses)))


def _spawn(tmp, port):
    cfg, factory, model = _build(tmp)
    before = _weights(model)
    train_distributed(model, cfg, factory, backend="gloo", use_spawn=True, world_size=2, master_port=port)
    after = _weights(model)
    final = torch.load(tmp / "ckpt" / "final.pt", map_location="cpu")["model"]
    assert all(torch.equal(after[k], final[k]) for k in after)
    assert any(not torch.equal(after[k], before[k]) for k in after)
    assert set(eval_test(model, factory, device=torch.device("cpu"))) == {"a", "b"}


def _run(mode, tmp):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")])))
    done = subprocess.run([sys.executable, __file__, mode, str(tmp), port], env=env, timeout=180,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-4000:]


def test_processes_share_weights_and_only_the_first_writes(tmp_path):
    _run("torchrun", tmp_path)
    weights = [torch.load(tmp_path / f"weights{r}.pt") for r in (0, 1)]
    logs = [json.loads((tmp_path / f"log{r}.json").read_text()) for r in (0, 1)]
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
    assert logs[0]["losses"] != logs[1]["losses"]                      # each process has its own data
    assert {"best.pt", "final.pt", "ckpt_step=0000002.pt"} <= set(logs[0]["saved"])
    assert logs[1]["saved"] == []


def test_spawn_returns_the_trained_weights(tmp_path):
    _run("spawn", tmp_path)


if __name__ == "__main__":
    mode, tmp, port = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    if mode == "spawn":
        _spawn(tmp, port)
    else:
        mp.spawn(_process, args=(tmp, port), nprocs=2)
