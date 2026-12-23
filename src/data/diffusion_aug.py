"""Step 4: Lightweight Conditional 1D-UNet DDPM trainer & sampler (strictly on 6 real train subjects)."""

from __future__ import annotations

import argparse
import math
import time
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data.common import (
    assert_adaptivehar_env,
    load_config,
    load_meta,
    resolve_project_path,
    save_dataset_npz,
    save_meta,
    unscale_windows,
)

NUM_CLASSES = 12
NULL_CLASS_ID = 12


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine noise schedule from Nichol & Dhariwal (2021)."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=1e-4, max=0.999).float()


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal diffusion timestep embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


def _num_groups(channels: int, target: int = 8) -> int:
    for g in (target, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ResBlock1D(nn.Module):
    """1D Residual Block with AdaGN / FiLM time + class conditioning."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale_shift = self.cond_proj(F.silu(cond)).unsqueeze(-1)
        scale, shift = scale_shift.chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class SelfAttention1D(nn.Module):
    """Lightweight Multi-Head Self-Attention at the 1D-UNet bottleneck."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)  # [B, L, C]
        out, _ = self.attn(h, h, h, need_weights=False)
        return x + out.transpose(1, 2)


class ConditionalUNet1D(nn.Module):
    """Lightweight Conditional 1D-UNet predicting noise epsilon for [B, 18, 128] IMU windows."""

    def __init__(
        self,
        in_channels: int = 18,
        base_channels: int = 64,
        channel_mults: Tuple[int, ...] = (1, 2, 4),
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        cond_dim = base_channels * 4
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels * 2),
            nn.Linear(base_channels * 2, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        # 12 classes + 1 null token (index 12) for Classifier-Free Guidance
        self.class_emb = nn.Embedding(num_classes + 1, cond_dim)

        self.in_conv = nn.Conv1d(in_channels, base_channels, kernel_size=3, padding=1)

        dims = [base_channels * m for m in channel_mults]
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        cur_ch = base_channels
        for lvl, d in enumerate(dims):
            self.enc_blocks.append(
                nn.ModuleList(
                    [
                        ResBlock1D(cur_ch, d, cond_dim, dropout),
                        ResBlock1D(d, d, cond_dim, dropout),
                    ]
                )
            )
            cur_ch = d
            self.downs.append(
                nn.Conv1d(cur_ch, cur_ch, kernel_size=4, stride=2, padding=1)
                if lvl < len(dims) - 1
                else nn.Identity()
            )

        self.mid_block1 = ResBlock1D(cur_ch, cur_ch, cond_dim, dropout)
        self.mid_attn = SelfAttention1D(cur_ch, num_heads=4)
        self.mid_block2 = ResBlock1D(cur_ch, cur_ch, cond_dim, dropout)

        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for lvl in reversed(range(len(dims))):
            d = dims[lvl]
            self.dec_blocks.append(
                nn.ModuleList(
                    [
                        ResBlock1D(cur_ch + d, d, cond_dim, dropout),
                        ResBlock1D(d, d, cond_dim, dropout),
                    ]
                )
            )
            cur_ch = d
            self.ups.append(
                nn.ConvTranspose1d(cur_ch, cur_ch, kernel_size=4, stride=2, padding=1)
                if lvl > 0
                else nn.Identity()
            )

        self.out_norm = nn.GroupNorm(_num_groups(cur_ch), cur_ch)
        self.out_conv = nn.Conv1d(cur_ch, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond = self.time_emb(t) + self.class_emb(y)
        h = self.in_conv(x)

        skips: List[torch.Tensor] = []
        for (b1, b2), down in zip(self.enc_blocks, self.downs):
            h = b1(h, cond)
            h = b2(h, cond)
            skips.append(h)
            h = down(h)

        h = self.mid_block1(h, cond)
        h = self.mid_attn(h)
        h = self.mid_block2(h, cond)

        for (b1, b2), up in zip(self.dec_blocks, self.ups):
            skip = skips.pop()
            h = torch.cat([h, skip], dim=1)
            h = b1(h, cond)
            h = b2(h, cond)
            h = up(h)

        return self.out_conv(F.silu(self.out_norm(h)))


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def _ddim_sample_batch(
    model: nn.Module,
    alphas_cumprod: torch.Tensor,
    y_cond: torch.Tensor,
    shape: Tuple[int, int, int],
    timesteps: int,
    ddim_steps: int,
    cfg_scale: float,
    x_clip_min: torch.Tensor,
    x_clip_max: torch.Tensor,
    sampling_mode: str = "sdedit",
    x_ref: Optional[torch.Tensor] = None,
    sdedit_t_range: Tuple[int, int] = (150, 250),
    ddim_eta: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Fast CFG-guided DDIM sampler supporting both 'sdedit' and 'pure_ddim'."""
    device = y_cond.device
    bsz = shape[0]
    y_null = torch.full((bsz,), NULL_CLASS_ID, device=device, dtype=torch.long)

    # Build ascending DDIM step grid in [0, timesteps - 1]
    full_grid = torch.linspace(0, timesteps - 1, ddim_steps, device=device).long().unique(sorted=True)

    if sampling_mode == "sdedit":
        if x_ref is None:
            raise ValueError("sdedit mode requires reference real training windows x_ref.")
        t_lo, t_hi = int(sdedit_t_range[0]), int(sdedit_t_range[1])
        t_mid = int(torch.randint(t_lo, t_hi + 1, (1,), device=device, generator=generator).item())
        # Snap to closest grid step >= t_mid
        valid_idx = torch.nonzero(full_grid >= t_mid, as_tuple=False).flatten()
        start_pos = int(valid_idx[0].item()) if valid_idx.numel() > 0 else len(full_grid) - 1
        t_start = int(full_grid[start_pos].item())

        noise = torch.randn(shape, device=device, generator=generator, dtype=torch.float32)
        ab_start = alphas_cumprod[t_start]
        x = torch.sqrt(ab_start) * x_ref + torch.sqrt(1.0 - ab_start) * noise
        rev_grid = torch.flip(full_grid[: start_pos + 1], dims=[0])
    elif sampling_mode == "pure_ddim":
        x = torch.randn(shape, device=device, generator=generator, dtype=torch.float32)
        rev_grid = torch.flip(full_grid, dims=[0])
    else:
        raise ValueError(f"Unsupported sampling_mode='{sampling_mode}'. Use 'sdedit' or 'pure_ddim'.")

    for idx in range(len(rev_grid)):
        t_cur = int(rev_grid[idx].item())
        t_prev = int(rev_grid[idx + 1].item()) if idx + 1 < len(rev_grid) else -1
        t_tensor = torch.full((bsz,), t_cur, device=device, dtype=torch.long)

        # Batched CFG forward pass
        x_in = torch.cat([x, x], dim=0)
        t_in = torch.cat([t_tensor, t_tensor], dim=0)
        y_in = torch.cat([y_cond, y_null], dim=0)
        eps_all = model(x_in, t_in, y_in)
        eps_cond, eps_uncond = eps_all.chunk(2, dim=0)
        eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

        ab_t = alphas_cumprod[t_cur]
        x0_pred = (x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
        x0_pred = torch.clamp(x0_pred, min=x_clip_min, max=x_clip_max)

        if t_prev < 0:
            x = x0_pred
        else:
            ab_prev = alphas_cumprod[t_prev]
            sigma = (
                ddim_eta
                * torch.sqrt((1.0 - ab_prev) / (1.0 - ab_t))
                * torch.sqrt(1.0 - ab_t / ab_prev)
            )
            dir_xt = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma ** 2, min=0.0)) * eps
            z = torch.randn(shape, device=device, generator=generator, dtype=torch.float32) if ddim_eta > 0 else 0.0
            x = torch.sqrt(ab_prev) * x0_pred + dir_xt + sigma * z

    return x


def _compute_balanced_class_counts(
    real_y: np.ndarray,
    total_target: int,
    power: float,
) -> np.ndarray:
    """Allocate synthetic sample counts across 12 classes with mild minority boosting."""
    counts = np.bincount(real_y, minlength=NUM_CLASSES).astype(np.float64)
    weights = np.power(np.maximum(counts, 1.0), power)
    probs = weights / weights.sum()
    raw_alloc = probs * total_target
    alloc = np.floor(raw_alloc).astype(np.int64)
    remainder = int(total_target - alloc.sum())
    if remainder > 0:
        frac = raw_alloc - alloc
        top_idx = np.argsort(-frac)[:remainder]
        alloc[top_idx] += 1
    assert int(alloc.sum()) == int(total_target)
    return alloc


def main(sample_only: bool = False) -> None:
    assert_adaptivehar_env()
    cfg = load_config()
    out_dir = cfg["output_dir"]
    meta_path = f"{out_dir}/meta.json"
    meta = load_meta(meta_path)
    d_cfg = cfg["diffusion_aug"]

    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(d_cfg.get("use_amp", True)) and device.type == "cuda"
    print(f"Diffusion device: {device} | AMP: {use_amp} | sample_only: {sample_only}")

    # Load STRICTLY the 6 real training subjects only
    base_npz = np.load(resolve_project_path(f"{out_dir}/train_baseline_6subj.npz"))
    X_real = base_npz["X"].astype(np.float32)
    X_raw_real = base_npz["X_raw"].astype(np.float32)
    y_real = base_npz["y"].astype(np.int64)
    sid_real = base_npz["subject_id"].astype(np.int64)
    mask_real = base_npz["missing_mask"].astype(bool)

    train_subjs = set(int(s) for s in meta["split"]["train_subjects"])
    val_subjs = set(int(s) for s in meta["split"]["val_subjects"])
    test_subjs = set(int(s) for s in meta["split"]["test_subjects"])
    assert set(int(s) for s in np.unique(sid_real)) == train_subjs
    assert train_subjs.isdisjoint(val_subjs) and train_subjs.isdisjoint(test_subjs)

    n_real = len(y_real)
    timesteps = int(d_cfg["timesteps"])
    betas = cosine_beta_schedule(timesteps).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_ab = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_ab = torch.sqrt(1.0 - alphas_cumprod)

    model = ConditionalUNet1D(
        in_channels=18,
        base_channels=int(d_cfg["base_channels"]),
        channel_mults=tuple(int(m) for m in d_cfg["channel_mults"]),
        num_classes=NUM_CLASSES,
        dropout=float(d_cfg["dropout"]),
    ).to(device)
    ema_model = deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"ConditionalUNet1D parameters: {n_params:,}")

    ckpt_dir = resolve_project_path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / d_cfg["checkpoint_name"]
    epochs = int(d_cfg["epochs"])

    if sample_only:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"--sample-only requested but checkpoint missing: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ema_model.load_state_dict(ckpt["ema_state_dict"])
        loss_history = [float(v) for v in ckpt["loss_history"]]
        train_seconds = float(ckpt.get("train_seconds", 1775.8))
        print(
            f"Loaded checkpoint {ckpt_path} | epochs={len(loss_history)} | "
            f"initial_loss={loss_history[0]:.5f} -> final_loss={loss_history[-1]:.5f}"
        )
    else:
        dataset = TensorDataset(torch.from_numpy(X_real), torch.from_numpy(y_real))
        loader = DataLoader(
            dataset,
            batch_size=int(d_cfg["batch_size"]),
            shuffle=True,
            drop_last=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(d_cfg["lr"]),
            weight_decay=float(d_cfg["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        cfg_drop_prob = float(d_cfg["cfg_drop_prob"])
        ema_decay = float(d_cfg["ema_decay"])

        loss_history = []
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0
            n_batches = 0

            for x0, y0 in loader:
                x0 = x0.to(device, non_blocking=True)
                y0 = y0.to(device, non_blocking=True)
                bsz = x0.size(0)

                t = torch.randint(0, timesteps, (bsz,), device=device, dtype=torch.long)
                noise = torch.randn_like(x0)
                s_ab = sqrt_ab[t].view(-1, 1, 1)
                s_omab = sqrt_one_minus_ab[t].view(-1, 1, 1)
                x_t = s_ab * x0 + s_omab * noise

                # Classifier-Free Guidance label dropout (15%)
                drop_mask = torch.rand(bsz, device=device) < cfg_drop_prob
                y_in = torch.where(drop_mask, torch.full_like(y0, NULL_CLASS_ID), y0)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred_noise = model(x_t, t, y_in)
                    loss = F.mse_loss(pred_noise, noise)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                _update_ema(ema_model, model, ema_decay)
                epoch_loss += float(loss.item())
                n_batches += 1

            scheduler.step()
            avg_loss = epoch_loss / max(n_batches, 1)
            loss_history.append(avg_loss)

            if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
                elapsed = time.perf_counter() - t0
                print(
                    f"  Epoch {epoch:>3d}/{epochs} | MSE Loss: {avg_loss:.5f} | "
                    f"LR: {scheduler.get_last_lr()[0]:.2e} | Elapsed: {elapsed:.1f}s"
                )

        train_seconds = time.perf_counter() - t0
        if not np.isfinite(loss_history[-1]):
            raise RuntimeError(f"Diffusion training produced non-finite loss: {loss_history[-1]}")

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict(),
                "config": d_cfg,
                "loss_history": loss_history,
                "train_seconds": train_seconds,
            },
            ckpt_path,
        )
        print(f"Saved diffusion checkpoint to {ckpt_path}")

    # Generate synthetic windows matching 4x real training count
    target_mult = int(d_cfg["target_multiplier"])
    n_synth = target_mult * n_real
    class_alloc = _compute_balanced_class_counts(
        y_real, total_target=n_synth, power=float(d_cfg.get("class_balance_power", 0.85))
    )

    # Channel-wise safe clipping bounds from real training windows
    x_clip_min = torch.from_numpy(X_real.min(axis=(0, 2)) - 2.0).to(device).view(1, 18, 1)
    x_clip_max = torch.from_numpy(X_real.max(axis=(0, 2)) + 2.0).to(device).view(1, 18, 1)

    # Build target label list and shuffle deterministically
    y_synth_list = []
    for cls_idx, cnt in enumerate(class_alloc):
        y_synth_list.append(np.full(int(cnt), cls_idx, dtype=np.int64))
    y_synth = np.concatenate(y_synth_list, axis=0)
    perm = rng.permutation(len(y_synth))
    y_synth = y_synth[perm]

    sampling_mode = str(d_cfg.get("sampling_mode", "sdedit"))
    ddim_steps = int(d_cfg.get("ddim_steps", 50))
    cfg_scale = float(d_cfg.get("cfg_scale", 2.0))
    ddim_eta = float(d_cfg.get("ddim_eta", 0.0))
    sdedit_t_range = (int(d_cfg["sdedit_t_range"][0]), int(d_cfg["sdedit_t_range"][1]))

    # Index real windows per class for SDEdit reference conditioning
    real_by_class = {c: np.flatnonzero(y_real == c) for c in range(NUM_CLASSES)}
    ref_indices = np.empty(n_synth, dtype=np.int64)
    for c in range(NUM_CLASSES):
        c_pos = np.flatnonzero(y_synth == c)
        if c_pos.size > 0:
            ref_indices[c_pos] = rng.choice(real_by_class[c], size=c_pos.size, replace=True)

    sample_gen = torch.Generator(device=device).manual_seed(seed + 999)
    sample_batch = 256
    synth_batches: List[np.ndarray] = []

    t_samp0 = time.perf_counter()
    ema_model.eval()
    for start in range(0, n_synth, sample_batch):
        end = min(start + sample_batch, n_synth)
        y_b = torch.from_numpy(y_synth[start:end]).to(device=device, dtype=torch.long)
        x_ref_b = (
            torch.from_numpy(X_real[ref_indices[start:end]]).to(device=device, dtype=torch.float32)
            if sampling_mode == "sdedit"
            else None
        )
        gen_b = _ddim_sample_batch(
            model=ema_model,
            alphas_cumprod=alphas_cumprod,
            y_cond=y_b,
            shape=(end - start, 18, int(cfg["window_size"])),
            timesteps=timesteps,
            ddim_steps=ddim_steps,
            cfg_scale=cfg_scale,
            x_clip_min=x_clip_min,
            x_clip_max=x_clip_max,
            sampling_mode=sampling_mode,
            x_ref=x_ref_b,
            sdedit_t_range=sdedit_t_range,
            ddim_eta=ddim_eta,
            generator=sample_gen,
        )
        synth_batches.append(gen_b.cpu().numpy().astype(np.float32))

    sample_seconds = time.perf_counter() - t_samp0
    X_synth = np.concatenate(synth_batches, axis=0)

    # Assign synthetic subject IDs 301..324 evenly across classes
    s_start = int(d_cfg.get("synthetic_subject_id_start", 301))
    num_synth_subjs = 24
    sid_synth = np.empty(n_synth, dtype=np.int64)
    cursor = 0
    for c in range(NUM_CLASSES):
        c_idx = np.flatnonzero(y_synth == c)
        for j, pos in enumerate(c_idx):
            sid_synth[pos] = s_start + ((cursor + j) % num_synth_subjs)
        cursor += len(c_idx)

    mask_synth = np.zeros_like(X_synth, dtype=bool)
    scaler_mean = np.asarray(meta["scaler"]["mean"], dtype=np.float64)
    scaler_std = np.asarray(meta["scaler"]["std"], dtype=np.float64)
    X_raw_synth = unscale_windows(X_synth, scaler_mean, scaler_std)

    # Concatenate with the 6 real training subjects
    X_comb = np.concatenate([X_real, X_synth], axis=0)
    X_raw_comb = np.concatenate([X_raw_real, X_raw_synth], axis=0)
    y_comb = np.concatenate([y_real, y_synth], axis=0)
    sid_comb = np.concatenate([sid_real, sid_synth], axis=0)
    mask_comb = np.concatenate([mask_real, mask_synth], axis=0)

    saved = save_dataset_npz(
        f"{out_dir}/train_diffusion_aug.npz",
        X_comb,
        X_raw_comb,
        y_comb,
        sid_comb,
        mask_comb,
    )
    unique_sids = sorted(int(x) for x in np.unique(sid_comb))
    print(
        f"Saved {saved} | total N={len(y_comb)} (real={n_real}, synth={n_synth}) | "
        f"sampling={sampling_mode} ({sample_seconds:.1f}s) | subjects={len(unique_sids)}"
    )

    meta["datasets"]["train_diffusion_aug"] = {
        "n": int(len(y_comb)),
        "n_real": int(n_real),
        "n_synthetic": int(n_synth),
        "subjects": unique_sids,
        "missing_rate": float(mask_comb.mean()),
        "class_counts": {str(i): int((y_comb == i).sum()) for i in range(12)},
        "synthetic_class_counts": {str(i): int((y_synth == i).sum()) for i in range(12)},
    }
    meta["diffusion_training"] = {
        "device": str(device),
        "amp_enabled": use_amp,
        "num_parameters": int(n_params),
        "epochs": epochs,
        "timesteps": timesteps,
        "sampling_mode": sampling_mode,
        "ddim_steps": ddim_steps,
        "cfg_scale": cfg_scale,
        "sdedit_t_range": list(sdedit_t_range),
        "initial_loss": float(loss_history[0]),
        "final_loss": float(loss_history[-1]),
        "min_loss": float(min(loss_history)),
        "train_seconds": float(train_seconds),
        "sample_seconds": float(sample_seconds),
        "checkpoint": str(ckpt_path.relative_to(resolve_project_path("."))),
    }
    save_meta(meta, meta_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Conditional 1D-UNet DDPM trainer & sampler.")
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="Load trained EMA checkpoint and run DDIM/SDEdit sampling without retraining.",
    )
    args = parser.parse_args()
    main(sample_only=args.sample_only)
