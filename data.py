"""Sliding-window dataset over the preprocessed per-building artifacts.

Artifacts are 43 ``<building>.npz`` files plus ``meta.json`` produced by the
public HEEW preprocessing pipeline. Each npz stores hourly arrays:
``x`` (T x 6 raw loads+weather), ``cdd``/``hdd``, ``month``, ``year``,
``time_feat`` (T x 4), ``week_feat`` etc.

Window layout (same protocol as the paper): lookback L=168 h, target the next
T steps; a window belongs to a split by the year of its target start.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

COOLING_MONTHS = frozenset({6, 7, 8, 9})
HEATING_MONTHS = frozenset({12, 1, 2, 3})


def month_to_season_idx(month: int) -> int:
    if month in COOLING_MONTHS:
        return 0
    if month in HEATING_MONTHS:
        return 1
    return 2


class SplitBuilder:
    def __init__(self, artifacts_dir: Path, train_years=(2017, 2018, 2019),
                 val_years=(2020,), test_years=(2021, 2022),
                 lookback: int = 168, pred_len: int = 24) -> None:
        self.dir = Path(artifacts_dir)
        meta = json.loads((self.dir / "meta.json").read_text())
        self.buildings: list[str] = meta["buildings"]
        self.season_adj = np.asarray(meta["season_adj"], dtype=np.float32)
        self.lookback, self.pred_len = lookback, pred_len
        self.year_splits = {"train": tuple(train_years),
                            "val": tuple(val_years),
                            "test": tuple(test_years)}
        self._cache: dict[str, dict[str, np.ndarray]] = {}

    def _load(self, building: str) -> dict[str, np.ndarray]:
        if building not in self._cache:
            z = np.load(self.dir / f"{building}.npz")
            self._cache[building] = {k: z[k] for k in z.files}
        return self._cache[building]

    def windows(self, split: str, buildings: list[str] | None = None):
        out: list[tuple[str, int]] = []
        years = self.year_splits[split]
        span = self.lookback + self.pred_len
        for b in (buildings or self.buildings):
            bt = self._load(b)
            for t_end in np.where(np.isin(bt["year"], years))[0]:
                t0 = int(t_end) - self.lookback
                if t0 < 0 or t0 + span > bt["x"].shape[0]:
                    continue
                out.append((b, t0))
        logger.info("split=%s windows=%d", split, len(out))
        return out

    def season_adj_tensor(self) -> torch.Tensor:
        return torch.from_numpy(self.season_adj)


class HEEWDataset(Dataset):
    def __init__(self, builder: SplitBuilder, split: str,
                 buildings: list[str] | None = None,
                 drop_nan_windows: bool = True) -> None:
        self.builder = builder
        self._load_cache: dict[str, dict[str, np.ndarray]] = {}
        self.windows = builder.windows(split, buildings)
        self.drop_nan = drop_nan_windows
        if drop_nan_windows:
            self.windows = [w for w in self.windows if self._is_finite(w)]
            logger.info("split=%s finite windows=%d", split, len(self.windows))

    def _arr(self, building: str) -> dict[str, np.ndarray]:
        if building not in self._load_cache:
            bt = self.builder._load(building)
            bt["peak"] = np.percentile(np.abs(bt["x"][:, :3]), 95, axis=0).astype(np.float32)
            self._load_cache[building] = bt
        return self._load_cache[building]

    def _is_finite(self, w) -> bool:
        b, t0 = w
        span = self.builder.lookback + self.builder.pred_len
        return bool(np.isfinite(self._arr(b)["x"][t0:t0 + span]).all())

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        b, t0 = self.windows[idx]
        bt = self._arr(b)
        lb, pl = self.builder.lookback, self.builder.pred_len
        x = bt["x"][t0:t0 + lb].T.copy()
        y = bt["x"][t0 + lb:t0 + lb + pl, :3].T.copy()
        anchor = bt["x"][t0 + lb - 1, :3].copy()
        t_target = t0 + lb
        month = int(bt["month"][t_target])
        season = np.zeros(3, dtype=np.float32)
        season[month_to_season_idx(month)] = 1.0
        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "cdd": torch.tensor(bt["cdd"][t_target], dtype=torch.float32),
            "hdd": torch.tensor(bt["hdd"][t_target], dtype=torch.float32),
            "season": torch.from_numpy(season),
            "time_feat": torch.from_numpy(bt["time_feat"][t_target].copy()),
            "anchor": torch.from_numpy(anchor),
            "peak": torch.from_numpy(bt["peak"].copy()),
            "month": month,
            "building": b,
        }
