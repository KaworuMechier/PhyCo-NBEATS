"""Fit the heating-only linear branch H-lin in closed form (ridge regression).

H-lin maps the 168 h heating input window to the next T heating values:
``W = (X^T X + lambda I)^-1 X^T Y`` with ``lambda = 1e-3 * trace(X^T X) / L``.
No seeds involved — the solution is deterministic.

    python fit_hlin.py --horizon 24 --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import HEEWDataset, SplitBuilder, month_to_season_idx
from model import HeatLinear

SEASONS = ["cool", "heat", "trans"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--out", type=Path, default=Path("checkpoints"))
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--lam-frac", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()

    T, L = args.horizon, 168
    builder = SplitBuilder(args.artifacts, lookback=L, pred_len=T)
    train = HEEWDataset(builder, "train")
    test = HEEWDataset(builder, "test")

    A = np.zeros((L + 1, L + 1))
    B = np.zeros((L + 1, T))
    n_train = 0
    for batch in DataLoader(train, batch_size=args.batch_size, shuffle=False, num_workers=0):
        f = np.concatenate([batch["x"][:, 2, :].numpy(), np.ones((batch["x"].shape[0], 1))], axis=1)
        t = batch["y"][:, 2, :].numpy()
        A += f.T @ f
        B += f.T @ t
        n_train += f.shape[0]

    lam = args.lam_frac * float(np.trace(A)) / L
    W = np.linalg.solve(A + lam * np.eye(L + 1), B)
    print(f"train windows={n_train}  lam={lam:.4g}  |W|max={np.abs(W).max():.4f}")

    model = HeatLinear(L, T)
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(W[:L].T).float())
        model.bias.copy_(torch.from_numpy(W[L, :]).float())
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / f"heatlin_h{T}.pt"
    torch.save({"model": model.state_dict(), "horizon": T, "fitted": "ridge", "lam": lam}, ckpt)

    # Heating-only test metrics (E/C outputs of H-lin are placeholders).
    model.eval()
    months = np.array([month_to_season_idx(int(test._arr(b)["month"][t0 + L]))
                       for b, t0 in test.windows])
    ae = {"all": 0.0, **{s: 0.0 for s in SEASONS}}
    ay = {"all": 0.0, **{s: 0.0 for s in SEASONS}}
    n = 0
    gidx = 0
    with torch.no_grad():
        for batch in DataLoader(test, args.batch_size, shuffle=False, num_workers=0):
            pred = model(batch["x"])[:, 2, :].clamp_min(0.0)
            true = batch["y"][:, 2, :]
            bsz = true.shape[0]
            err = (pred - true).abs()
            ae["all"] += float(err.sum()); ay["all"] += float(true.abs().sum()); n += err.numel()
            mm = months[gidx:gidx + bsz]
            for si, sn in enumerate(SEASONS):
                keep = torch.from_numpy(mm == si)
                ae[sn] += float(err[keep].sum()); ay[sn] += float(true[keep].abs().sum())
            gidx += bsz
    metrics = {
        "overall": {"heating": {"nmae": ae["all"] / max(ay["all"], 1e-12),
                                 "mae": ae["all"] / max(n, 1)}},
        "heating_by_season": {sn: ae[sn] / max(ay[sn], 1e-12) for sn in SEASONS},
    }
    out_json = Path("results/load_metrics") / f"heatlin_h{T}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2))
    print(f"heating NMAE={metrics['overall']['heating']['nmae']:.4f} "
          f"MAE={metrics['overall']['heating']['mae']:.4f}")
    print("saved ->", ckpt, "|", out_json)


if __name__ == "__main__":
    main()
