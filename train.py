"""Train the PhyCo-NBEATS backbone (paper protocol: NMAE loss, 75 epochs, 3 seeds).

Reproduces the main table / ablation table when run for every horizon & seed:

    python train.py --variant full --device cuda:0
    python train.py --variant no_eesm --device cuda:0
    ...

Each run writes ``<out>/<variant>_h<H>_s<SEED>.json`` (metrics + params),
matching the files shipped in ``results/runs/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import HEEWDataset, SplitBuilder
from evaluate import evaluate_loader
from model import PhyCoNBEATS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Component ablations used in the paper (everything else = full model).
VARIANTS: dict[str, dict] = {
    "full": {},
    "no_psd": dict(scale_mode="stats", scale_use_anchor=False,
                   scale_use_cond=False, scale_use_linear=False),
    "no_anchor": dict(scale_use_anchor=False),
    "no_cond": dict(scale_use_cond=False),
    "no_linear": dict(scale_use_linear=False),
    "no_eesm": dict(use_eesm=False),
    "mlp_encoder": dict(season_encoder="mlp"),
    "amp_clamp": dict(shape_renorm=True),
    "zero_init": dict(init_mode="zero"),
    "week_base": dict(use_week_base=True),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loader(ds, batch_size: int, workers: int, shuffle: bool, seed: int = 42) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0,
                      generator=g if shuffle else None)


def nmae_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-window NMAE (Eq. 2), mean over the batch."""
    diff = (pred - target).abs().mean(dim=(1, 2))
    denom = target.abs().mean(dim=(1, 2)).clamp_min(1e-2)
    return (diff / denom).mean()


@torch.no_grad()
def run_epoch(model, dl, device, amp_dtype, train: bool, opt=None, clip: float = 1.0,
              ema=None, ema_decay: float = 0.0) -> float:
    model.train(train)
    total = 0.0
    n = 0
    for batch in dl:
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        target = batch["y"].float()
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_dtype is not None):
                pred = model(batch)["pred"]
                loss = nmae_loss(pred.float(), target)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                if ema is not None:
                    with torch.no_grad():
                        msd = model.state_dict()
                        for k, v in ema.items():
                            v.mul_(ema_decay).add_(msd[k].detach().float(), alpha=1.0 - ema_decay)
        total += float(loss) * target.shape[0]
        n += target.shape[0]
    return total / max(n, 1)


def train_one(args, h: int, seed: int, artifacts: Path, out: Path, device: torch.device) -> dict:
    set_seed(seed)
    cfg = dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
               weight_decay=args.weight_decay, warmup=args.warmup,
               patience=args.patience, ema=args.ema, workers=args.workers)
    builder = SplitBuilder(artifacts, lookback=168, pred_len=h)
    train_ds = HEEWDataset(builder, "train")
    val_ds = HEEWDataset(builder, "val")
    test_ds = HEEWDataset(builder, "test")

    model = PhyCoNBEATS(pred_len=h, lookback=168, **VARIANTS[args.variant]).to(device)
    model.load_season_adj(builder.season_adj_tensor().numpy())
    if args.init_checkpoint:
        ck = torch.load(args.init_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, end_factor=1.0,
                                             total_iters=max(cfg["warmup"], 1))
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(cfg["epochs"] - cfg["warmup"], 1), eta_min=1e-5)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warm, cos], milestones=[max(cfg["warmup"], 1)])

    amp_dtype = torch.bfloat16 if (args.amp == "bf16" and device.type == "cuda") else None
    tr = loader(train_ds, cfg["batch_size"], cfg["workers"], True, seed)
    va = loader(val_ds, cfg["batch_size"], cfg["workers"], False)
    ema_state = ({k: v.detach().clone().float() for k, v in model.state_dict().items()}
                 if cfg["ema"] > 0 else None)

    best, best_epoch, history = float("inf"), -1, []
    run_dir = out / f"{args.variant}_h{h}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        tr_loss = run_epoch(model, tr, device, amp_dtype, True, opt, args.grad_clip,
                            ema_state, cfg["ema"])
        if ema_state is not None:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
            va_loss = run_epoch(model, va, device, amp_dtype, False)
            if va_loss < best:
                best, best_epoch = va_loss, epoch
                torch.save({"model": {k: v.clone() for k, v in model.state_dict().items()},
                            "epoch": epoch, "horizon": h, "ema": True},
                           run_dir / "best.pt")
            model.load_state_dict(backup)
        else:
            va_loss = run_epoch(model, va, device, amp_dtype, False)
            if va_loss < best:
                best, best_epoch = va_loss, epoch
                torch.save({"model": model.state_dict(), "epoch": epoch, "horizon": h},
                           run_dir / "best.pt")
        sched.step()
        history.append({"epoch": epoch, "train": tr_loss, "val": va_loss,
                        "time_s": round(time.time() - t0, 1)})
        if epoch % 5 == 0:
            logger.info("%s h%d s%d epoch %d val=%.4f", args.variant, h, seed, epoch, va_loss)
        if epoch - best_epoch >= cfg["patience"]:
            break

    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ck["model"])
    metrics = evaluate_loader(model, test_ds, device=device,
                              batch_size=args.batch_size, workers=0)
    record = {"variant": args.variant, "horizon": h, "seed": seed,
              "best_epoch": best_epoch, "params": int(sum(p.numel() for p in model.parameters())),
              "metrics": metrics}
    (out / f"{args.variant}_h{h}_s{seed}.json").write_text(json.dumps(record, indent=2))
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    return record


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=list(VARIANTS), default="full")
    p.add_argument("--horizons", type=int, nargs="+", default=[24, 48, 72, 96, 168])
    p.add_argument("--seeds", type=int, nargs="+", default=[2024, 2025, 2026])
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--out", type=Path, default=Path("results/runs"))
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--epochs", type=int, default=75)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--amp", choices=["bf16", "off"], default="bf16")
    p.add_argument("--init-checkpoint", type=Path, default=None)
    args = p.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else
        ("mps" if torch.backends.mps.is_available() else "cpu"))
    logger.info("device=%s variant=%s", device, args.variant)
    args.out.mkdir(parents=True, exist_ok=True)
    for h in args.horizons:
        for seed in args.seeds:
            rec = train_one(args, h, seed, args.artifacts, args.out, device)
            logger.info("done h=%d s=%d nmae=%.4f", h, seed,
                        rec["metrics"]["overall"]["nmae"])


if __name__ == "__main__":
    main()
