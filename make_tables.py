"""Regenerate the paper tables from the shipped result JSONs (no GPU needed).

    python make_tables.py                     # -> tables/*.md
    python make_tables.py --out tables

Main table, final-model (CR) row, component ablations and the heating-scope
table are recomputed from ``results/`` with 3-seed means.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HORIZONS = [24, 48, 72, 96, 168]
SEEDS = [2024, 2025, 2026]
CH = ["electricity", "cooling", "heating"]

MAIN = [("e7", "PhyCo-NBEATS"), ("e11", "PhyCo-NBEATS-CW"), ("patchtst", "PatchTST"),
        ("itransformer", "iTransformer"), ("timexer", "TimeXer"),
        ("timemixer", "TimeMixer"), ("xpatch", "xPatch"), ("mamba", "Mamba"),
        ("nhits", "N-HiTS"), ("nbeats_g", "N-BEATS-G"), ("nbeats_i", "N-BEATS-I"),
        ("nlinear", "NLinear"), ("dlinear", "DLinear"), ("rlinear", "RLinear"),
        ("naive_seasonal", "Seasonal naive"), ("naive_persistence", "Persistence")]

ABL = [("ab_no_psd", "w/o P-SD"), ("ab_no_anchor", "w/o Anchor"),
       ("ab_no_cond", "w/o Cond"),
       ("ab_no_eesm", "w/o EESM"), ("ab_mlp_encoder", "w/o Patch Attn"),
       ("ab_amp_clamp", "w/o Free Assembly"), ("ab_zero_init", "Restore Zero-Init"),
       ("ab_week_base", "Restore Week Base")]


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def pooled(runs: Path, name: str, h: int) -> tuple[float, float]:
    vals = []
    for s in SEEDS:
        d = _load(runs / f"{name}_h{h}_s{s}.json")
        if d:
            vals.append(float(d["overall"]["nmae"]))
    return (float(np.mean(vals)), float(np.std(vals, ddof=1))) if vals else (float("nan"), float("nan"))


def fmt(v: float) -> str:
    return f"{v:.4f}" if np.isfinite(v) else "—"


def table_main(runs: Path) -> str:
    lines = ["# Table. Pooled NMAE (3-seed mean)", "",
             "| Model | " + " | ".join(f"{h} h" for h in HORIZONS) + " | Mean |",
             "|---" * (len(HORIZONS) + 2) + "|"]
    rows = []
    for key, label in MAIN:
        means = [pooled(runs, key, h)[0] for h in HORIZONS]
        rows.append((np.mean(means), key, label, means))
    rows.sort(key=lambda r: r[0])
    for mean, key, label, means in rows:
        cells = [fmt(v) for v in means]
        bold = key == "e7"
        if bold:
            cells = [f"**{c}**" for c in cells]
        name = f"**{label}**" if bold else label
        avg = f"**{mean:.4f}**" if bold else f"{mean:.4f}"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {avg} |")
    return "\n".join(lines)


def table_cr(routing: Path) -> str:
    lines = ["# Table. Final model PhyCo-NBEATS-CR (routed heating)", "",
             "| Horizon | Pooled NMAE | Heating NMAE | Heating MAE | Active-window NMAE |",
             "|---|---|---|---|---|"]
    rows = []
    for h in HORIZONS:
        d = _load(routing / f"routing_split_h{h}.json")
        if not d:
            continue
        d = d.get(str(h), d)
        mean = d["mean"]["route"]
        act = d.get("route_heating_active", {})
        rows.append((h, mean["pooled_nmae"], mean["heating"]["nmae"],
                     mean["heating"]["mae"], act.get("nmae", float("nan"))))
    for h, p, n, m, a in rows:
        lines.append(f"| {h} h | {p:.4f} | {n:.4f} | {m:.4f} | {a:.4f} |")
    lines.append(f"| Mean | {np.mean([r[1] for r in rows]):.4f} | — | — | — |")
    return "\n".join(lines)


def table_ablation(runs: Path) -> str:
    base = {h: pooled(runs, "e7", h)[0] for h in HORIZONS}
    lines = ["# Table. Component ablations (pooled NMAE)", "",
             "| Variant | " + " | ".join(f"{h} h" for h in HORIZONS) + " | Mean |",
             "|---" * (len(HORIZONS) + 2) + "|"]
    full_mean = np.mean([base[h] for h in HORIZONS])
    lines.append("| Full model | " + " | ".join(fmt(base[h]) for h in HORIZONS)
                 + f" | {full_mean:.4f} |")
    for key, label in ABL:
        means = [pooled(runs, key, h)[0] for h in HORIZONS]
        lines.append(f"| {label} | " + " | ".join(fmt(v) for v in means)
                     + f" | {np.mean(means):.4f} |")
    lines.append("")
    lines.append("Note: `w/o Linear` is omitted — the original checkpoints were "
                 "identical to the full model (the flag was not applied during that "
                 "run). Retrain with `python train.py --variant no_linear` to obtain "
                 "a valid row.")
    return "\n".join(lines)


def table_heating(load_dir: Path, routing: Path) -> str:
    """Heating NMAE by scope: backbone vs CR (H-lin) vs PatchTST, 24 h / 168 h."""
    e7 = _load(load_dir / "load_metrics_e7_75.json")
    pt = _load(load_dir / "load_metrics.json")
    pt_act = _load(load_dir / "load_metrics_active_e11.json")
    rows = []
    for h in (24, 168):
        e7_full = np.mean([e7[str(h)][str(s)]["e7"]["overall"]["heating"]["nmae"] for s in SEEDS])
        pt_full = np.mean([pt[str(h)][str(s)]["patchtst"]["overall"]["heating"]["nmae"] for s in SEEDS])
        e7_act = np.mean([e7[str(h)][str(s)]["e7"]["heating_active"]["nmae"] for s in SEEDS])
        pt_active = np.mean([pt_act[str(h)][str(s)]["patchtst"]["heating_active"]["nmae"] for s in SEEDS])
        e7_heat = np.mean([e7[str(h)][str(s)]["e7"]["by_season"]["heat"]["heating"]["nmae"] for s in SEEDS])
        pt_heat = np.mean([pt[str(h)][str(s)]["patchtst"]["by_season"]["heat"]["heating"]["nmae"] for s in SEEDS])
        route = _load(routing / f"routing_split_h{h}.json")
        route = route.get(str(h), route)
        cr_full = route["mean"]["route"]["heating"]["nmae"]
        cr_act = route.get("route_heating_active", {}).get("nmae", float("nan"))
        hl = _load(load_dir / f"heatlin_h{h}.json")
        cr_heat = hl["heating_by_season"]["heat"] if hl else float("nan")
        rows.append((h, e7_full, cr_full, pt_full, e7_act, cr_act, pt_active,
                     e7_heat, cr_heat, pt_heat))
    lines = ["# Table. Heating NMAE by scope (24 h / 168 h)", "",
             "| Scope | PhyCo-NBEATS | PhyCo-NBEATS-CR | PatchTST |", "|---|---|---|---|"]
    names = ["Full (clipped)", "Active windows", "Heating season"]
    for i, name in enumerate(names):
        cells = []
        for off in (0, 1, 2):
            v24 = rows[0][1 + off + 3 * i]
            v168 = rows[1][1 + off + 3 * i]
            cells.append(f"{v24:.4f} / {v168:.4f}" if np.isfinite(v24) and np.isfinite(v168) else "—")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Note: the CR heating-season column is filled by `fit_hlin.py` "
                 "(it writes results/load_metrics/heatlin_h*.json).")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("tables"))
    args = p.parse_args()
    runs = args.results / "runs"
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {
        "main_result.md": table_main(runs),
        "cr_final.md": table_cr(args.results / "routing"),
        "ablation.md": table_ablation(runs),
        "heating_scope.md": table_heating(args.results / "load_metrics", args.results / "routing"),
    }
    for name, text in tables.items():
        (args.out / name).write_text(text + "\n")
        print(text, "\n")
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
