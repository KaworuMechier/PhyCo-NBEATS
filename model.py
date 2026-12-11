"""PhyCo-NBEATS-CR: single-file model definition (submission / review version).

The whole model — physics-conditioned scale flow (P-SD), trend/season N-BEATS
stacks, patch-attention encoder, EESM spectral enhancement, free-form assembly,
the heating-only linear branch (H-lin) and the channel-routed final model
PhyCo-NBEATS-CR — lives in this one file. Only ``torch`` is required.

Data flow (e7 / final configuration):

    pattern stream : RevIN -> TrendStack -> (EESM -> SeasonStack(patch attn)) -> f_pattern
    scale stream   : ScalePredictor(stats + anchor + CDD/HDD) + linear level map
    assembly       : y = mu_hat + f_shape * sigma_hat
    final (CR)     : y[:, :2] from the backbone, y[:, 2] from H-lin

The module names mirror the released checkpoints (``checkpoints/*.pt``), so
``model.load_state_dict(torch.load(...)["model"])`` works out of the box.

Reference: "Anchors, Not Cages: Physics-Conditioned N-BEATS for Lightweight
Multi-Energy Load Forecasting".
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

N_ALL_CH = 6   # electricity / cooling / heating + temperature / dew point / pressure
N_LOADS = 3    # the three load channels

DEFAULT_SEASON_ADJ = (
    (1.0, 0.3, 0.1),
    (1.0, 0.3, 0.1),
    (1.0, 0.3, 0.1),
)


# --------------------------------------------------------------------------- #
# Normalisation and basis functions
# --------------------------------------------------------------------------- #
class RevIN(nn.Module):
    """Forward-only instance normalisation; scale restoration is handled by P-SD."""

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.var(dim=-1, keepdim=True, unbiased=False).sqrt().clamp_min(self.eps)
        return (x - mean) / std, mean, std


def polynomial_basis(length: int, degree: int) -> torch.Tensor:
    """(degree+1, length) polynomials in t/L."""
    t = torch.linspace(0.0, 1.0, length, dtype=torch.float32)
    return torch.stack([t**i for i in range(degree + 1)], dim=0)


def fourier_basis(length: int, harmonics: int) -> torch.Tensor:
    """(2*harmonics, length) Fourier basis."""
    t = torch.arange(length, dtype=torch.float32) / float(length)
    rows = []
    for k in range(1, harmonics + 1):
        rows.append(torch.cos(2.0 * math.pi * k * t))
        rows.append(torch.sin(2.0 * math.pi * k * t))
    return torch.stack(rows, dim=0)


def ewma_trend(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Causal EWMA trend, x: (B, C, L)."""
    L = x.shape[2]
    num = torch.zeros_like(x[:, :, 0])
    den = torch.zeros_like(num)
    outs = []
    for t in range(L):
        num = num * (1.0 - alpha) + x[:, :, t] * alpha
        den = den * (1.0 - alpha) + alpha
        outs.append(num / den.clamp_min(1e-8))
    return torch.stack(outs, dim=-1)


# --------------------------------------------------------------------------- #
# EESM: energy-enhanced spectral module
# --------------------------------------------------------------------------- #
class EESM(nn.Module):
    """rFFT -> spectral flip -> learnable mask -> irFFT (zero-init = identity)."""

    def __init__(self, channels: int, lookback: int, pred_len: int) -> None:
        super().__init__()
        self.K = lookback // 2 + 1
        self.Kp = pred_len // 2 + 1
        self.mask = nn.Parameter(torch.zeros(channels, self.K))
        self.excess_weight = nn.Parameter(torch.zeros(self.Kp, self.K))
        self.excess_bias = nn.Parameter(torch.zeros(self.Kp))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spec = torch.fft.rfft(x, dim=-1)
        flipped = torch.flip(spec, dims=[-1])
        enhanced = spec + flipped * self.mask.unsqueeze(0)
        x_ea = torch.fft.irfft(enhanced, n=x.shape[-1], dim=-1)
        return x_ea, spec, flipped

    def excess(self, flipped: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=flipped.device.type, enabled=False):
            re = F.linear(flipped.real.float(), self.excess_weight.float(), self.excess_bias.float())
            im = F.linear(flipped.imag.float(), self.excess_weight.float())
            return torch.complex(re, im)

    @staticmethod
    def restore_energy(forecast: torch.Tensor, excess_spec: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=forecast.device.type, enabled=False):
            f_spec = torch.fft.rfft(forecast.float(), dim=-1)
            out = torch.fft.irfft(f_spec - excess_spec, n=forecast.shape[-1], dim=-1)
        return out.to(forecast.dtype)

    @staticmethod
    def band_energy_ratio(spec: torch.Tensor, n_bands: int = 3) -> torch.Tensor:
        power = spec.real**2 + spec.imag**2
        K = power.shape[-1]
        edges = [round(i * K / n_bands) for i in range(n_bands + 1)]
        band = torch.stack(
            [power[..., edges[i]:edges[i + 1]].sum(-1) for i in range(n_bands)], dim=-1
        ).sum(1)
        return band / band.sum(-1, keepdim=True).clamp_min(1e-8)


# --------------------------------------------------------------------------- #
# P-SD: physics-conditioned scale predictor
# --------------------------------------------------------------------------- #
class ScalePredictor(nn.Module):
    """stats (+ anchor) (+ CDD/HDD/season/time) -> delta_mu_seq, sigma_hat."""

    def __init__(
        self,
        n_channels: int = 6,
        n_loads: int = 3,
        pred_len: int = 24,
        hidden: int = 64,
        use_anchor: bool = True,
        use_cond: bool = True,
        min_std: float = 0.05,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        self.n_loads = n_loads
        self.pred_len = pred_len
        in_dim = 2 * n_channels
        if use_anchor:
            in_dim += n_loads
        if use_cond:
            in_dim += 2 + 3 + 4
        self.use_anchor = use_anchor
        self.use_cond = use_cond
        self.min_std = min_std
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_loads * pred_len + n_loads),
        )
        last_w, last_b = self.net[-1].weight, self.net[-1].bias
        if zero_init:
            nn.init.zeros_(last_w)
            nn.init.zeros_(last_b)
            with torch.no_grad():
                last_b[self.n_loads * pred_len:].fill_(float(math.log(math.expm1(0.1))))

    def forward(self, window_mu, window_std, anchor, cdd, hdd, season, time_feat):
        parts = [window_mu, window_std]
        if self.use_anchor:
            parts.append(anchor)
        if self.use_cond:
            parts += [cdd.unsqueeze(-1), hdd.unsqueeze(-1), season, time_feat]
        out = self.net(torch.cat(parts, dim=-1))
        n_seq = self.n_loads * self.pred_len
        delta_mu_seq = out[:, :n_seq].view(-1, self.n_loads, self.pred_len)
        sigma_hat = F.softplus(out[:, n_seq:]) + self.min_std
        return delta_mu_seq, sigma_hat


# --------------------------------------------------------------------------- #
# N-BEATS stacks and patch-attention encoder
# --------------------------------------------------------------------------- #
class _BasisStack(nn.Module):
    def __init__(self, lookback, pred_len, width, basis_b, basis_f,
                 n_layers=2, free_head=False, init_mode="zero",
                 dropout=0.0, use_mlp_encoder=True):
        super().__init__()
        self.register_buffer("basis_b", basis_b, persistent=False)
        self.register_buffer("basis_f", basis_f, persistent=False)
        self.k_b, self.k_f = int(basis_b.shape[0]), int(basis_f.shape[0])
        self.n_layers = max(2, int(n_layers))
        self.enc1 = nn.Linear(lookback, width) if use_mlp_encoder else None
        self.enc_mid = (
            nn.ModuleList(nn.Linear(width, width) for _ in range(self.n_layers - 2))
            if use_mlp_encoder else None
        )
        self.enc2 = nn.Linear(width, width) if use_mlp_encoder else None
        self.head_b = nn.Linear(width, self.k_b) if use_mlp_encoder else None
        self.head_f = nn.Linear(width, self.k_f) if use_mlp_encoder else None
        self.free_head = nn.Linear(width, pred_len) if (free_head and use_mlp_encoder) else None
        if init_mode == "zero" and self.head_f is not None:
            nn.init.zeros_(self.head_f.weight)
            nn.init.zeros_(self.head_f.bias)
        if self.free_head is not None and init_mode == "zero":
            nn.init.zeros_(self.free_head.weight)
            nn.init.zeros_(self.free_head.bias)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.enc1(x)))
        for layer in self.enc_mid:
            h = self.drop(F.gelu(layer(h)))
        return self.drop(F.gelu(self.enc2(h)))

    def project(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cb = self.head_b(h)
        cf = self.head_f(h)[:, :N_LOADS]
        forecast = torch.einsum("bck,kt->bct", cf, self.basis_f)
        if self.free_head is not None:
            forecast = forecast + self.free_head(h)[:, :N_LOADS]
        backcast = torch.einsum("bck,kl->bcl", cb, self.basis_b)
        return backcast, forecast


class PatchAttentionEncoder(nn.Module):
    """Patch tokenisation + Transformer encoder (channel-independent weights)."""

    def __init__(self, lookback, pred_len, k_b, patch_len=24, patch_stride=12,
                 d_model=48, n_layers=2, n_heads=4, ffn=96, dropout=0.0,
                 init_mode="zero"):
        super().__init__()
        assert (lookback - patch_len) % patch_stride == 0
        self.patch_len, self.patch_stride = patch_len, patch_stride
        self.n_patches = (lookback - patch_len) // patch_stride + 1
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head_f = nn.Linear(self.n_patches * d_model, pred_len)
        self.head_b = nn.Linear(self.n_patches * d_model, k_b)
        if init_mode == "zero":
            nn.init.zeros_(self.head_f.weight)
            nn.init.zeros_(self.head_f.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        tokens = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_stride)
        h = self.embed(tokens) + self.pos
        h = self.enc(h.reshape(b * c, self.n_patches, -1))
        return h.reshape(b, c, -1)


class TrendStack(_BasisStack):
    def __init__(self, lookback, pred_len, width, degree, basis="poly",
                 ewma_alpha=0.1, dropout=0.0):
        super().__init__(lookback, pred_len, width,
                         polynomial_basis(lookback, degree),
                         polynomial_basis(pred_len, degree), dropout=dropout)
        self.basis_kind, self.ewma_alpha = basis, ewma_alpha

    def forward(self, x):
        trend_comp = ewma_trend(x, self.ewma_alpha) if self.basis_kind == "ewma" else x
        backcast, forecast = self.project(self.encode(x))
        return backcast, forecast, trend_comp


class SeasonStack(_BasisStack):
    def __init__(self, lookback, pred_len, width, harmonics, n_layers=2,
                 free_head=False, init_mode="zero", dropout=0.0, encoder="mlp",
                 patch_len=24, patch_stride=12, pa_d_model=48, pa_layers=2,
                 pa_heads=4, pa_ff=96):
        use_mlp = encoder == "mlp"
        super().__init__(lookback, pred_len, width,
                         fourier_basis(lookback, harmonics),
                         fourier_basis(pred_len, harmonics),
                         n_layers=n_layers, free_head=free_head,
                         init_mode=init_mode, dropout=dropout,
                         use_mlp_encoder=use_mlp)
        self.pa = (
            PatchAttentionEncoder(
                lookback=lookback, pred_len=pred_len, k_b=self.k_b,
                patch_len=patch_len, patch_stride=patch_stride,
                d_model=pa_d_model, n_layers=pa_layers, n_heads=pa_heads,
                ffn=pa_ff, dropout=dropout, init_mode=init_mode,
            ) if encoder == "patch" else None
        )

    def forward(self, x):
        if self.pa is not None:
            h = self.pa(x)
            cb = self.pa.head_b(h)
            cf = self.pa.head_f(h)[:, :N_LOADS]
            return torch.einsum("bck,kl->bcl", cb, self.basis_b), cf
        return self.project(self.encode(x))


# --------------------------------------------------------------------------- #
# Backbone
# --------------------------------------------------------------------------- #
class PhyCoNBEATS(nn.Module):
    """Physics-conditioned N-BEATS backbone (e7 / CR backbone)."""

    def __init__(
        self,
        lookback: int = 168,
        pred_len: int = 24,
        trend_basis: str = "poly",
        trend_width: int = 64,
        trend_degree: int = 2,
        ewma_alpha: float = 0.1,
        season_width: int = 96,
        season_harmonics: int = 8,
        season_layers: int = 2,
        season_free_head: bool = False,
        enc_dropout: float = 0.1,
        season_encoder: str = "patch",
        pa_patch_len: int = 24,
        pa_stride: int = 12,
        pa_d_model: int = 48,
        pa_layers: int = 2,
        pa_heads: int = 4,
        pa_ff: int = 96,
        use_week_base: bool = False,
        shape_renorm: bool = False,
        init_mode: str = "random",
        use_eesm: bool = True,
        scale_mode: str = "hybrid",
        scale_hidden: int = 64,
        scale_use_anchor: bool = True,
        scale_use_cond: bool = True,
        scale_use_linear: bool = True,
        scale_min_std: float = 0.05,
        revin_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        assert scale_mode in ("stats", "anchor", "hybrid")
        self.lookback, self.pred_len = lookback, pred_len
        self.scale_mode = scale_mode
        self.use_week_base = use_week_base
        self.shape_renorm = shape_renorm
        self.init_mode = init_mode

        self.revin = RevIN(eps=revin_eps)
        self.trend = TrendStack(lookback, pred_len, trend_width, trend_degree,
                                trend_basis, ewma_alpha, dropout=enc_dropout)
        self.season = SeasonStack(
            lookback, pred_len, season_width, season_harmonics,
            n_layers=season_layers, free_head=season_free_head,
            init_mode=init_mode, dropout=enc_dropout, encoder=season_encoder,
            patch_len=pa_patch_len, patch_stride=pa_stride,
            pa_d_model=pa_d_model, pa_layers=pa_layers,
            pa_heads=pa_heads, pa_ff=pa_ff,
        )
        self.eesm = EESM(N_ALL_CH, lookback, pred_len) if use_eesm else None
        self.scale = ScalePredictor(
            n_channels=N_ALL_CH, pred_len=pred_len, hidden=scale_hidden,
            use_anchor=scale_use_anchor and scale_mode in ("stats", "hybrid"),
            use_cond=scale_use_cond and scale_mode in ("stats", "hybrid"),
            min_std=scale_min_std, zero_init=(init_mode == "zero"),
        )
        self.scale_linear = (
            nn.Linear(lookback, pred_len)
            if scale_use_linear and scale_mode != "anchor" else None
        )
        if self.scale_linear is not None and init_mode == "zero":
            nn.init.zeros_(self.scale_linear.weight)
            nn.init.zeros_(self.scale_linear.bias)

        self.register_buffer(
            "season_adj",
            torch.tensor(DEFAULT_SEASON_ADJ, dtype=torch.float32).expand(3, 3, 3).contiguous(),
            persistent=False,
        )

    def load_season_adj(self, arr: Any) -> None:
        with torch.no_grad():
            self.season_adj.copy_(torch.as_tensor(arr, dtype=self.season_adj.dtype))

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = batch["x"]
        anchor = batch["anchor"]
        cdd, hdd = batch["cdd"], batch["hdd"]
        season, time_feat = batch["season"], batch["time_feat"]

        window_mu = x.mean(dim=-1)
        window_std = x.std(dim=-1, unbiased=False).clamp_min(1e-5)

        xn, _, _ = self.revin(x)
        bc_trend, f_trend, _ = self.trend(xn)
        r1 = xn - bc_trend

        if self.eesm is not None:
            r1_in, spec, flipped = self.eesm(r1)
            band_energy = self.eesm.band_energy_ratio(spec)
        else:
            r1_in, band_energy = r1, torch.zeros(x.shape[0], 3, device=x.device)

        bc_season, f_season = self.season(r1_in)
        if self.eesm is not None:
            f_season = self.eesm.restore_energy(f_season, self.eesm.excess(flipped[:, :3]))

        f_pattern = f_trend + f_season
        if self.shape_renorm:
            mu_p = f_pattern.mean(dim=-1, keepdim=True)
            sd_p = f_pattern.std(dim=-1, keepdim=True, unbiased=False).clamp_min(0.1)
            f_shape = (f_pattern - mu_p) / sd_p
        else:
            f_shape = f_pattern

        week_base = x[:, :3, : self.pred_len]
        if self.scale_mode == "anchor":
            mu_hat = anchor.unsqueeze(-1).expand(-1, -1, self.pred_len).contiguous()
            sigma_hat = window_std[:, :3].clamp_min(0.05)
        else:
            delta_mu, sigma_hat = self.scale(window_mu, window_std, anchor, cdd, hdd, season, time_feat)
            mu_hat = week_base + delta_mu if self.use_week_base else delta_mu
            if self.scale_linear is not None:
                mu_hat = mu_hat + self.scale_linear(x[:, :3])

        pred = mu_hat + f_shape * sigma_hat.unsqueeze(-1)
        return {"pred": pred, "mu_hat": mu_hat, "sigma_hat": sigma_hat,
                "band_energy": band_energy}

    def param_count(self) -> dict[str, int]:
        by_mod = {}
        for name in ("trend", "season", "eesm", "scale"):
            mod = getattr(self, name, None)
            if mod is not None:
                by_mod[name] = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        if self.scale_linear is not None:
            by_mod["scale_linear"] = sum(p.numel() for p in self.scale_linear.parameters())
        by_mod["total"] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return by_mod


# --------------------------------------------------------------------------- #
# H-lin (heating-only linear branch) and the routed final model
# --------------------------------------------------------------------------- #
class HeatLinear(nn.Module):
    """Heating input window (L) -> next T heating values; T*(L+1) parameters."""

    def __init__(self, lookback: int = 168, pred_len: int = 24) -> None:
        super().__init__()
        self.lookback, self.pred_len = lookback, pred_len
        self.weight = nn.Parameter(torch.zeros(pred_len, lookback))
        self.bias = nn.Parameter(torch.zeros(pred_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        heat = F.linear(x[:, 2, :], self.weight, self.bias)
        out = x[:, :3, -1:].repeat(1, 1, self.pred_len).clone()
        out[:, 2, :] = heat
        return out


class PhyCoNBEATS_CR(nn.Module):
    """Final model: electricity/cooling from the backbone, heating from H-lin."""

    def __init__(self, backbone: PhyCoNBEATS, hlin: HeatLinear) -> None:
        super().__init__()
        self.backbone = backbone
        self.hlin = hlin

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = dict(self.backbone(batch))
        heat = self.hlin(batch["x"])[:, 2, :].unsqueeze(1)
        out["pred"] = torch.cat([out["pred"][:, :2, :], heat], dim=1)
        return out

    def param_count(self) -> dict[str, int]:
        pc = self.backbone.param_count()
        pc["hlin"] = sum(p.numel() for p in self.hlin.parameters())
        pc["total"] = pc["total"] + pc["hlin"]
        return pc
