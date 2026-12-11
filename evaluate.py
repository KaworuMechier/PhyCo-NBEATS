"""Evaluate the backbone or the final routed model PhyCo-NBEATS-CR.

Reproduces the per-channel / per-season / active-window numbers with the shipped
checkpoints (no training needed):

    python evaluate.py --horizon 24 --seed 2024              # final model (CR)
    python evaluate.py --horizon 168 --seed 2024 --no-hlin    # backbone only

Metrics: pooled NMAE/MAE/RMSE/corr, per-channel NMAE/MAE, per-season NMAE,
and heating NMAE restricted to active windows (window-mean heating > 10% of the
building's heating p95, the paper's 68% subset).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import HEEWDataset, SplitBuilder, month_to_season_idx
from model import HeatLinear, PhyCoNBEATS, PhyCoNBEATS_CR

CH = ["electricity", "cooling", "heating"]
SEASONS = ["cool", "heat", "trans"]


def _load_state(path: Path, device) -> dict:
    ck = torch.load(path, map_location=device, weights_only=True)
    state = ck.get("model", ck)
    out = {}
    for k, v in state.items():
        if "forecaster." in k:          # H-lin checkpoints may be adapter-wrapped
            k = k.split("forecaster.", 1)[1]
        if k.startswith("peak") or k in ("epoch", "horizon", "ema", "fitted", "lam"):
            continue
        out[k] = v
    return out


def load_backbone(path: Path, horizon: int, device) -> PhyCoNBEATS:
    model = PhyCoNBEATS(pred_len=horizon)
    model.load_state_dict(_load_state(path, device))
    return model.to(device).eval()


def load_hlin(path: Path, horizon: int, device) -> HeatLinear:
    model = HeatLinear(168, horizon)
    model.load_state_dict(_load_state(path, device))
    return model.to(device).eval()


def build_cr(backbone_path: Path, hlin_path: Path, horizon: int, device) -> PhyCoNBEATS_CR:
    return PhyCoNBEATS_CR(load_backbone(backbone_path, horizon, device),
                          load_hlin(hlin_path, horizon, device)).to(device).eval()


@torch.no_grad()
def evaluate_loader(model, ds, device, batch_size: int = 512, workers: int = 0,
                    max_batches: int | None = None) -> dict:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    months = np.array([month_to_season_idx(int(ds._arr(b)["month"][t0 + 168]))
                       for b, t0 in ds.windows])

    ae = np.zeros(3); se = np.zeros(3); ay = np.zeros(3); sy = np.zeros(3)
    sp = np.zeros(3); st = np.zeros(3); spp = np.zeros(3); stt = np.zeros(3); spt = np.zeros(3)
    seas_ae = {s: 0.0 for s in SEASONS}; seas_ay = {s: 0.0 for s in SEASONS}
    heat_seas_ae = {s: 0.0 for s in SEASONS}; heat_seas_ay = {s: 0.0 for s in SEASONS}
    act_ae = act_ay = 0.0
    n_act = n_win = 0
    gidx = 0
    for bi, batch in enumerate(loader):
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        pred = model(batch)["pred"].float().clamp_min(0.0)
        true = batch["y"].float()
        bs = true.shape[0]
        e = (pred - true).abs()
        ae += e.sum(dim=(0, 2)).cpu().numpy()
        se += (e ** 2).sum(dim=(0, 2)).cpu().numpy()
        ay += true.abs().sum(dim=(0, 2)).cpu().numpy()
        sy += (true ** 2).sum(dim=(0, 2)).cpu().numpy()
        sp += pred.sum(dim=(0, 2)).cpu().numpy()
        st += true.sum(dim=(0, 2)).cpu().numpy()
        spp += (pred ** 2).sum(dim=(0, 2)).cpu().numpy()
        stt += (true ** 2).sum(dim=(0, 2)).cpu().numpy()
        spt += (pred * true).sum(dim=(0, 2)).cpu().numpy()

        for si, sn in enumerate(SEASONS):
            m = months[gidx:gidx + bs] == si
            if m.any():
                mm = torch.from_numpy(m).to(device)
                seas_ae[sn] += float(e[mm].sum())
                seas_ay[sn] += float(true[mm].abs().sum())
                heat_seas_ae[sn] += float(e[mm][:, 2].sum())
                heat_seas_ay[sn] += float(true[mm][:, 2].abs().sum())

        peak_h = batch["peak"].float()[:, 2]
        act = true[:, 2, :].mean(dim=1) > 0.1 * peak_h
        act_ae += float(e[act][:, 2].sum())
        act_ay += float(true[act][:, 2].abs().sum())
        n_act += int(act.sum()) * true.shape[2]
        n_win += bs
        gidx += bs
        if max_batches and bi + 1 >= max_batches:
            break

    n = n_win * true.shape[2]
    nmae_c = np.where(ay > 0, ae / np.maximum(ay, 1e-12), np.nan)
    mae_c = ae / max(n, 1)
    rmse_c = np.sqrt(se / max(n, 1))
    corr_c = []
    for ci in range(3):
        den = np.sqrt(max(n * spp[ci] - sp[ci] ** 2, 1e-12) * max(n * stt[ci] - st[ci] ** 2, 1e-12))
        corr_c.append(float((n * spt[ci] - sp[ci] * st[ci]) / den) if n > 1 else float("nan"))
    return {
        "overall": {
            "nmae": float(ae.sum() / max(ay.sum(), 1e-12)),
            "mae": float(ae.sum() / max(3 * n, 1)),
            "rmse": float(np.sqrt(se.sum() / max(3 * n, 1))),
            "corr": float(np.nanmean(corr_c)),
        },
        "by_channel": {
            ch: {"nmae": float(nmae_c[i]), "mae": float(mae_c[i]),
                 "rmse": float(rmse_c[i]), "corr": corr_c[i]}
            for i, ch in enumerate(CH)
        },
        "by_season": {sn: {"nmae": float(seas_ae[sn] / max(seas_ay[sn], 1e-12))}
                      for sn in SEASONS},
        "heating_by_season": {sn: float(heat_seas_ae[sn] / max(heat_seas_ay[sn], 1e-12))
                              for sn in SEASONS},
        "heating_active": {
            "nmae": float(act_ae / max(act_ay, 1e-12)),
            "mae": float(act_ae / max(n_act, 1)),
            "share": float(n_act / max(n_win * true.shape[2], 1)),
            "windows": n_act // true.shape[2],
        },
        "n_windows": n_win,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--backbone", type=Path, default=None)
    p.add_argument("--hlin", type=Path, default=None)
    p.add_argument("--no-hlin", action="store_true", help="evaluate the backbone only")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--max-batches", type=int, default=None)
    args = p.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else
        ("mps" if torch.backends.mps.is_available() else "cpu"))
    backbone = args.backbone or Path(f"checkpoints/backbone_h{args.horizon}_s{args.seed}.pt")
    hlin = args.hlin or Path(f"checkpoints/heatlin_h{args.horizon}.pt")
    if args.no_hlin or not hlin.exists():
        model = load_backbone(backbone, args.horizon, device)
        tag = "backbone"
    else:
        model = build_cr(backbone, hlin, args.horizon, device)
        tag = "CR"

    builder = SplitBuilder(args.artifacts, lookback=168, pred_len=args.horizon)
    test_ds = HEEWDataset(builder, "test")
    metrics = evaluate_loader(model, test_ds, device, args.batch_size, max_batches=args.max_batches)

    print(f"[{tag}] h={args.horizon} seed={args.seed} windows={metrics['n_windows']}")
    print(f"  pooled NMAE={metrics['overall']['nmae']:.4f}  MAE={metrics['overall']['mae']:.4f}")
    for ch in CH:
        m = metrics["by_channel"][ch]
        print(f"  {ch:12s} NMAE={m['nmae']:.4f}  MAE={m['mae']:.4f}")
    print(f"  heating active NMAE={metrics['heating_active']['nmae']:.4f} "
          f"(share {metrics['heating_active']['share']:.2f})")
    print(f"  heating by season: " +
          ", ".join(f"{k}={v:.4f}" for k, v in metrics["heating_by_season"].items()))

    if args.out is None:
        args.out = Path("results/eval") / f"{tag}_h{args.horizon}_s{args.seed}.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"tag": tag, "horizon": args.horizon,
                                    "seed": args.seed, "metrics": metrics}, indent=2))
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
