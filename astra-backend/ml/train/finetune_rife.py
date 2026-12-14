"""
Student-Only Fine-Tuning of Practical-RIFE v4.25 on GOES-16 Kelvin Crops
========================================================================
File: ml/train/finetune_rife.py

Reads memmap uint16 caches from ml/cache/{train,val}, trains IFNet student
output only with L1 + 0.5 * Laplacian-pyramid L1 + 0.1 * (1 - SSIM), bf16
autocast, AdamW (lr=2e-5, warmup + cosine), fixed val set with Farneback &
pretrained-RIFE reference lines, TensorBoard + train.log, best/latest
checkpoints with --resume, --hours wall-clock budget, and 8-eval patience.
"""

import argparse
import datetime
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.processing.kelvin_metrics import compute_kelvin_metrics
from app.processing.methods import FarnebackMethod
from app.processing.refinement_model import SSIMLoss


def _parse_iso(ts: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _decode_u16_to_kelvin(arr_u16: np.ndarray) -> np.ndarray:
    return arr_u16.astype(np.float32) * 0.01 + 150.0


class LaplacianPyramidL1Loss(nn.Module):
    """3-level Gaussian/Laplacian pyramid L1 loss in float32."""

    def __init__(self, levels: int = 3):
        super().__init__()
        self.levels = levels
        kernel = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32)
        k2d = (kernel[:, None] * kernel[None, :]) / 256.0
        self.register_buffer("kernel", k2d.unsqueeze(0).unsqueeze(0))

    def _conv_gauss(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        k = self.kernel.expand(c, 1, 5, 5).to(dtype=x.dtype, device=x.device)
        return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), k, groups=c)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = torch.tensor(0.0, dtype=torch.float32, device=pred.device)
        cur_p, cur_t = pred.float(), target.float()
        for lvl in range(self.levels):
            down_p = F.avg_pool2d(self._conv_gauss(cur_p), 2)
            down_t = F.avg_pool2d(self._conv_gauss(cur_t), 2)
            up_p = F.interpolate(down_p, size=cur_p.shape[-2:], mode="bilinear", align_corners=False)
            up_t = F.interpolate(down_t, size=cur_t.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss + (2.0 ** lvl) * F.l1_loss(cur_p - up_p, cur_t - up_t)
            cur_p, cur_t = down_p, down_t
        return loss / float(self.levels)


class SobelGradL1Loss(nn.Module):
    """Sobel gradient L1 loss: mean(|Sobel_x(p) - Sobel_x(g)| + |Sobel_y(p) - Sobel_y(g)|)."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32)
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = F.pad(pred.float(), (1, 1, 1, 1), mode="reflect")
        g = F.pad(target.float(), (1, 1, 1, 1), mode="reflect")
        px = F.conv2d(p, self.kx)
        py = F.conv2d(p, self.ky)
        gx = F.conv2d(g, self.kx)
        gy = F.conv2d(g, self.ky)
        return F.l1_loss(px, gx) + F.l1_loss(py, gy)


class RifeTrainDataset(Dataset):
    """Randomly samples (block, loc, T0, T1, GT, t) from uint16 memmap cache."""

    def __init__(
        self,
        cache_dir: str,
        crop_size: int = 256,
        min_gap_min: int = 20,
        max_gap_min: int = 60,
        kelvin_min: float = 170.0,
        kelvin_span: float = 170.0,
        seed: int = 42,
        virtual_len: int = 100000,
    ):
        self.cache_dir = Path(cache_dir)
        self.crop_size = crop_size
        self.kelvin_min = kelvin_min
        self.kelvin_span = kelvin_span
        self.virtual_len = virtual_len
        self.rng = np.random.default_rng(seed)

        with open(self.cache_dir / "index.json", "r", encoding="utf-8") as f:
            self.index = json.load(f)

        self.blocks = []
        self.memmaps = []
        self.valid_triplets: List[List[Tuple[int, int, int, float]]] = []

        for blk in self.index["blocks"]:
            mm = np.memmap(
                self.cache_dir / blk["memmap_file"],
                dtype=np.uint16,
                mode="r",
                shape=tuple(blk["shape"]),
            )
            scans = blk["scans"]
            times = [_parse_iso(s["timestamp_start"]) for s in scans]
            triplets = []
            for i in range(len(times)):
                for j in range(i + 2, len(times)):
                    gap_min = (times[j] - times[i]).total_seconds() / 60.0
                    if min_gap_min <= gap_min <= max_gap_min:
                        total_s = (times[j] - times[i]).total_seconds()
                        for k in range(i + 1, j):
                            t_val = (times[k] - times[i]).total_seconds() / total_s
                            triplets.append((i, j, k, float(t_val)))
            if triplets and blk["shape"][0] > 0:
                self.blocks.append(blk)
                self.memmaps.append(mm)
                self.valid_triplets.append(triplets)

        if not self.blocks:
            raise RuntimeError(f"No valid 20-60 min triplets found in {cache_dir}")

    def __len__(self) -> int:
        return self.virtual_len

    def __getitem__(self, _: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b_idx = int(self.rng.integers(0, len(self.blocks)))
        mm = self.memmaps[b_idx]
        n_loc, _, h, w = mm.shape
        loc_idx = int(self.rng.integers(0, n_loc))
        i, j, k, t_val = self.valid_triplets[b_idx][int(self.rng.integers(0, len(self.valid_triplets[b_idx])))]

        f0 = _decode_u16_to_kelvin(mm[loc_idx, i])
        f1 = _decode_u16_to_kelvin(mm[loc_idx, j])
        gt = _decode_u16_to_kelvin(mm[loc_idx, k])

        # Random 256x256 sub-crop from 384x384
        y0 = int(self.rng.integers(0, h - self.crop_size + 1))
        x0 = int(self.rng.integers(0, w - self.crop_size + 1))
        f0 = f0[y0:y0 + self.crop_size, x0:x0 + self.crop_size]
        f1 = f1[y0:y0 + self.crop_size, x0:x0 + self.crop_size]
        gt = gt[y0:y0 + self.crop_size, x0:x0 + self.crop_size]

        # Random spatial flips & rot90
        if self.rng.random() < 0.5:
            f0, f1, gt = f0[::-1].copy(), f1[::-1].copy(), gt[::-1].copy()
        if self.rng.random() < 0.5:
            f0, f1, gt = f0[:, ::-1].copy(), f1[:, ::-1].copy(), gt[:, ::-1].copy()
        rot_k = int(self.rng.integers(0, 4))
        if rot_k > 0:
            f0 = np.rot90(f0, rot_k).copy()
            f1 = np.rot90(f1, rot_k).copy()
            gt = np.rot90(gt, rot_k).copy()

        # Random temporal reversal
        if self.rng.random() < 0.5:
            f0, f1 = f1, f0
            t_val = 1.0 - t_val

        n0 = np.clip((f0 - self.kelvin_min) / self.kelvin_span, 0.0, 1.0).astype(np.float32)
        n1 = np.clip((f1 - self.kelvin_min) / self.kelvin_span, 0.0, 1.0).astype(np.float32)
        ngt = np.clip((gt - self.kelvin_min) / self.kelvin_span, 0.0, 1.0).astype(np.float32)

        t0_t = torch.from_numpy(n0).unsqueeze(0).repeat(3, 1, 1)
        t1_t = torch.from_numpy(n1).unsqueeze(0).repeat(3, 1, 1)
        gt_t = torch.from_numpy(ngt).unsqueeze(0)
        return t0_t, t1_t, gt_t, torch.tensor([t_val], dtype=torch.float32)


def build_fixed_val_set(
    cache_dir: str,
    n_samples: int = 64,
    crop_size: int = 256,
    min_gap_min: int = 20,
    max_gap_min: int = 60,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Build deterministic fixed validation samples in float32 Kelvin."""
    ds = RifeTrainDataset(
        cache_dir=cache_dir,
        crop_size=crop_size,
        min_gap_min=min_gap_min,
        max_gap_min=max_gap_min,
        seed=seed,
        virtual_len=n_samples,
    )
    rng = np.random.default_rng(seed)
    items = []
    for _ in range(n_samples):
        b_idx = int(rng.integers(0, len(ds.blocks)))
        mm = ds.memmaps[b_idx]
        n_loc, _, h, w = mm.shape
        loc_idx = int(rng.integers(0, n_loc))
        i, j, k, t_val = ds.valid_triplets[b_idx][int(rng.integers(0, len(ds.valid_triplets[b_idx])))]
        y0 = (h - crop_size) // 2
        x0 = (w - crop_size) // 2
        f0 = _decode_u16_to_kelvin(mm[loc_idx, i, y0:y0 + crop_size, x0:x0 + crop_size])
        f1 = _decode_u16_to_kelvin(mm[loc_idx, j, y0:y0 + crop_size, x0:x0 + crop_size])
        gt = _decode_u16_to_kelvin(mm[loc_idx, k, y0:y0 + crop_size, x0:x0 + crop_size])
        items.append((f0, f1, gt, t_val))
    return items


@torch.no_grad()
def evaluate_flownet_on_val(
    flownet: nn.Module,
    val_items: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    device: torch.device,
    k_min: float,
    k_span: float,
) -> Dict[str, Optional[float]]:
    flownet.eval()
    mses, rmses, maes, psnrs, ssims, colds, sharps, lap_vars = [], [], [], [], [], [], [], []
    for f0, f1, gt, t_val in val_items:
        n0 = np.clip((f0 - k_min) / k_span, 0.0, 1.0).astype(np.float32)
        n1 = np.clip((f1 - k_min) / k_span, 0.0, 1.0).astype(np.float32)
        t0 = torch.from_numpy(n0).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(device)
        t1 = torch.from_numpy(n1).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(device)
        t_tensor = torch.tensor([[t_val]], dtype=torch.float32, device=device)
        _, _, merged = flownet(torch.cat((t0, t1), 1), timestep=t_tensor, scale_list=[16, 8, 4, 2, 1], training=False)
        pred_norm = merged[-1].mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)
        pred_k = (np.clip(pred_norm, 0.0, 1.0) * k_span + k_min).astype(np.float32)
        m = compute_kelvin_metrics(pred_k, gt)
        mses.append(m["mse"])
        rmses.append(m["rmse"])
        maes.append(m["mae"])
        psnrs.append(m["psnr_db"])
        ssims.append(m["ssim"])
        if m["cold_pixel_rmse"] is not None:
            colds.append(m["cold_pixel_rmse"])
        if m["sharpness_ratio"] is not None:
            sharps.append(m["sharpness_ratio"])
        if m["laplacian_var_ratio"] is not None:
            lap_vars.append(m["laplacian_var_ratio"])
    flownet.train()
    mean_rmse = float(np.mean(rmses))
    mean_sharp = float(np.mean(sharps)) if sharps else 1.0
    composite = mean_rmse + 3.0 * (1.0 - mean_sharp)
    return {
        "mse": float(np.mean(mses)),
        "rmse": mean_rmse,
        "mae": float(np.mean(maes)),
        "psnr_db": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "cold_pixel_rmse": float(np.mean(colds)) if colds else None,
        "sharpness_ratio": mean_sharp,
        "laplacian_var_ratio": float(np.mean(lap_vars)) if lap_vars else None,
        "composite": float(composite),
    }


def evaluate_farneback_on_val(val_items: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]) -> Dict[str, float]:
    fb = FarnebackMethod()
    rmses, maes, psnrs, ssims = [], [], [], []
    for f0, f1, gt, t_val in val_items:
        pred_k = fb.reconstruct(f0, f1, t_val)
        m = compute_kelvin_metrics(pred_k, gt)
        rmses.append(m["rmse"])
        maes.append(m["mae"])
        psnrs.append(m["psnr_db"])
        ssims.append(m["ssim"])
    return {
        "rmse": float(np.mean(rmses)),
        "mae": float(np.mean(maes)),
        "psnr_db": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
    }


def _save_checkpoint(
    path: Path,
    flownet: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_val_rmse: float,
    no_improve_evals: int,
    rife_cfg: Dict[str, Any],
    best_composite: float = float("inf"),
    grad_w: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "best_val_rmse": best_val_rmse,
            "best_composite": best_composite,
            "grad_w": grad_w,
            "no_improve_evals": no_improve_evals,
            "rife_version": rife_cfg["version"],
            "kelvin_min": rife_cfg["kelvin_min"],
            "kelvin_max": rife_cfg["kelvin_max"],
            "kelvin_span": rife_cfg["kelvin_span"],
            "pad_multiple": rife_cfg["pad_multiple"],
            "model_state_dict": flownet.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Practical-RIFE v4.25 (student-only) on Kelvin crops")
    parser.add_argument("--config", type=str, default="ml/configs/rife_ft.yaml")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--train-cache", type=str, default=None)
    parser.add_argument("--val-cache", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--val-samples", type=int, default=None)
    parser.add_argument("--hours", type=float, default=0.0, help="Wall-clock budget in hours (0 = unlimited)")
    parser.add_argument("--grad-target-ratio", type=float, default=None, help="Target w*L_grad / L1 ratio (0.5 for v2a, 1.5 for v2b)")
    parser.add_argument("--grad-calib-steps", type=int, default=100, help="Steps over which to measure initial loss magnitudes")
    parser.add_argument("--resume", nargs="?", const="auto", default=None, help="Resume from latest.pth or given path")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as cf:
        cfg = yaml.safe_load(cf)

    exp_name = args.name or cfg["experiment_name"]
    rife_cfg = cfg["rife"]
    data_cfg = cfg["data"]
    tr_cfg = cfg["train"]
    loss_cfg = cfg["loss"]

    train_cache = args.train_cache or data_cfg["train_cache"]
    val_cache = args.val_cache or data_cfg["val_cache"]
    max_steps = args.max_steps if args.max_steps is not None else int(tr_cfg["max_steps"])
    eval_every = args.eval_every if args.eval_every is not None else int(tr_cfg["eval_every"])
    val_samples = args.val_samples if args.val_samples is not None else int(data_cfg["val_samples"])

    seed = int(data_cfg["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    run_dir = Path("ml/runs") / exp_name
    ckpt_dir = Path("ml/checkpoints") / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("finetune_rife")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(tr_cfg.get("use_bf16", True)) and device.type == "cuda"

    # Load Practical-RIFE IFNet
    repo_dir = Path(rife_cfg["repo_dir"]).resolve()
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from train_log.RIFE_HDv3 import Model as RifeModel

    rife_model = RifeModel()
    flownet_pkl = Path(rife_cfg["weights_dir"]) / "flownet.pkl"
    state = torch.load(str(flownet_pkl), map_location=device, weights_only=False)
    rife_model.flownet.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=False)
    flownet = rife_model.flownet.to(device).float()

    k_min = float(rife_cfg["kelvin_min"])
    k_span = float(rife_cfg["kelvin_span"])

    # Fixed validation set + horizontal reference lines
    val_items = build_fixed_val_set(
        cache_dir=val_cache,
        n_samples=val_samples,
        crop_size=int(data_cfg["crop_size"]),
        min_gap_min=int(data_cfg["min_gap_min"]),
        max_gap_min=int(data_cfg["max_gap_min"]),
        seed=seed,
    )
    ref_fb = evaluate_farneback_on_val(val_items)
    ref_rife = evaluate_flownet_on_val(flownet, val_items, device, k_min, k_span)
    logger.info(
        "Reference Farneback  (fixed %d val): RMSE=%.3f K | MAE=%.3f K | PSNR=%.2f dB | SSIM=%.4f",
        len(val_items), ref_fb["rmse"], ref_fb["mae"], ref_fb["psnr_db"], ref_fb["ssim"],
    )
    logger.info(
        "Reference RIFE v%s (fixed %d val): RMSE=%.3f K | MAE=%.3f K | PSNR=%.2f dB | SSIM=%.4f",
        rife_cfg["version"], len(val_items), ref_rife["rmse"], ref_rife["mae"], ref_rife["psnr_db"], ref_rife["ssim"],
    )

    train_ds = RifeTrainDataset(
        cache_dir=train_cache,
        crop_size=int(data_cfg["crop_size"]),
        min_gap_min=int(data_cfg["min_gap_min"]),
        max_gap_min=int(data_cfg["max_gap_min"]),
        kelvin_min=k_min,
        kelvin_span=k_span,
        seed=seed,
        virtual_len=max_steps * int(tr_cfg["batch_size"]) * int(tr_cfg["grad_accum_steps"]) + 1000,
    )
    train_loader = DataLoader(train_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW(
        flownet.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    warmup_steps = int(tr_cfg["warmup_steps"])

    def lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(max(1, warmup_steps))
        progress = float(cur_step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    l1_fn = nn.L1Loss()
    lap_fn = LaplacianPyramidL1Loss(levels=3).to(device)
    ssim_fn = SSIMLoss(window_size=11, in_channels=1).to(device)
    grad_fn = SobelGradL1Loss().to(device)

    grad_target_ratio = (
        float(args.grad_target_ratio)
        if args.grad_target_ratio is not None
        else float(loss_cfg.get("grad_target_ratio", 0.0))
    )
    grad_w: Optional[float] = 0.0 if grad_target_ratio <= 0.0 else None

    start_step = 0
    best_val_rmse = float("inf")
    best_composite = float("inf")
    no_improve_evals = 0

    if args.resume is not None:
        resume_path = ckpt_dir / "latest.pth" if args.resume == "auto" else Path(args.resume)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        flownet.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = int(ckpt["step"])
        best_val_rmse = float(ckpt["best_val_rmse"])
        best_composite = float(ckpt.get("best_composite", float("inf")))
        if "grad_w" in ckpt and grad_target_ratio > 0.0:
            grad_w = float(ckpt["grad_w"])
        no_improve_evals = int(ckpt.get("no_improve_evals", 0))
        logger.info(
            "Resumed from %s at step=%d (best_val_rmse=%.3f K, best_composite=%.3f, grad_w=%.6f)",
            resume_path, start_step, best_val_rmse, best_composite, float(grad_w or 0.0),
        )

    writer = SummaryWriter(log_dir=str(run_dir))
    grad_accum = int(tr_cfg["grad_accum_steps"])
    log_every = int(tr_cfg["log_every"])
    patience_evals = int(tr_cfg["patience_evals"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    loader_iter = iter(train_loader)

    # Measure initial loss magnitudes over 100 steps and calibrate grad_w if needed
    if grad_w is None and grad_target_ratio > 0.0:
        calib_steps = max(1, int(args.grad_calib_steps))
        flownet.eval()
        m_l1, m_lap, m_ssim, m_grad = [], [], [], []
        with torch.no_grad():
            for _ in range(calib_steps):
                try:
                    t0_b, t1_b, gt_b, t_b = next(loader_iter)
                except StopIteration:
                    loader_iter = iter(train_loader)
                    t0_b, t1_b, gt_b, t_b = next(loader_iter)
                t0_b = t0_b.to(device, non_blocking=True)
                t1_b = t1_b.to(device, non_blocking=True)
                gt_b = gt_b.to(device, non_blocking=True)
                t_b = t_b.to(device, non_blocking=True).view(-1, 1, 1, 1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, _, merged = flownet(torch.cat((t0_b, t1_b), 1), timestep=t_b, scale_list=[16, 8, 4, 2, 1], training=False)
                    pred_f32 = merged[-1].mean(dim=1, keepdim=True).float()
                gt_f32 = gt_b.float()
                m_l1.append(float(l1_fn(pred_f32, gt_f32).item()))
                m_lap.append(float(lap_fn(pred_f32, gt_f32).item()))
                m_ssim.append(float(ssim_fn(torch.clamp(pred_f32, 0.0, 1.0), gt_f32).item()))
                m_grad.append(float(grad_fn(pred_f32, gt_f32).item()))
        mean_l1 = float(np.mean(m_l1))
        mean_lap = float(np.mean(m_lap))
        mean_ssim = float(np.mean(m_ssim))
        mean_grad = float(np.mean(m_grad))
        grad_w = grad_target_ratio * (mean_l1 / max(mean_grad, 1e-8))
        logger.info(
            "Loss calibration (%d steps): L1=%.5f | Lap=%.5f | 1-SSIM=%.5f | L_grad=%.5f -> chosen grad_w=%.6f (w*L_grad=%.5f, target=%.2fx L1)",
            calib_steps, mean_l1, mean_lap, mean_ssim, mean_grad, grad_w, grad_w * mean_grad, grad_target_ratio,
        )

    flownet.train()
    t_start_wall = time.time()
    t_window = time.time()
    running_loss = 0.0
    running_l1, running_lap, running_ssim, running_grad = 0.0, 0.0, 0.0, 0.0
    printed_startup_perf = False

    for step in range(start_step + 1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            try:
                t0_b, t1_b, gt_b, t_b = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                t0_b, t1_b, gt_b, t_b = next(loader_iter)

            t0_b = t0_b.to(device, non_blocking=True)
            t1_b = t1_b.to(device, non_blocking=True)
            gt_b = gt_b.to(device, non_blocking=True)
            t_b = t_b.to(device, non_blocking=True).view(-1, 1, 1, 1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, _, merged = flownet(
                    torch.cat((t0_b, t1_b), 1),
                    timestep=t_b,
                    scale_list=[16, 8, 4, 2, 1],
                    training=False,
                )
                pred_gray = merged[-1].mean(dim=1, keepdim=True)

            # Loss in float32 for numerical stability
            pred_f32 = pred_gray.float()
            gt_f32 = gt_b.float()
            l_l1 = l1_fn(pred_f32, gt_f32)
            l_lap = lap_fn(pred_f32, gt_f32)
            l_ssim = ssim_fn(torch.clamp(pred_f32, 0.0, 1.0), gt_f32)
            l_grad = grad_fn(pred_f32, gt_f32)
            loss = (
                float(loss_cfg["l1_weight"]) * l_l1
                + float(loss_cfg["lap_weight"]) * l_lap
                + float(loss_cfg["ssim_weight"]) * l_ssim
                + float(grad_w) * l_grad
            ) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())
            running_l1 += float(l_l1.item()) / float(grad_accum)
            running_lap += float(l_lap.item()) / float(grad_accum)
            running_ssim += float(l_ssim.item()) / float(grad_accum)
            running_grad += float(l_grad.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(flownet.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running_loss += step_loss

        if not printed_startup_perf and step >= min(start_step + 10, max_steps):
            dt = max(time.time() - t_window, 1e-6)
            its = (step - start_step) / dt
            vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
            logger.info("Startup perf: %.2f it/s | Peak VRAM: %.2f GB | bf16=%s", its, vram_gb, use_bf16)
            printed_startup_perf = True

        if step % log_every == 0:
            avg_loss = running_loss / float(log_every)
            avg_l1 = running_l1 / float(log_every)
            avg_lap = running_lap / float(log_every)
            avg_ssim = running_ssim / float(log_every)
            avg_grad = running_grad / float(log_every)
            running_loss = 0.0
            running_l1, running_lap, running_ssim, running_grad = 0.0, 0.0, 0.0, 0.0
            dt = max(time.time() - t_window, 1e-6)
            its = log_every / dt
            t_window = time.time()
            cur_lr = scheduler.get_last_lr()[0]
            writer.add_scalar("train/loss", avg_loss, step)
            writer.add_scalar("train/l1", avg_l1, step)
            writer.add_scalar("train/lap", avg_lap, step)
            writer.add_scalar("train/1_minus_ssim", avg_ssim, step)
            writer.add_scalar("train/grad_l1", avg_grad, step)
            writer.add_scalar("train/lr", cur_lr, step)
            writer.add_scalar("train/it_per_sec", its, step)
            logger.info(
                "Step %5d/%d | loss=%.4f (L1=%.4f, Lap=%.4f, SSIM_l=%.4f, Grad=%.4f) | lr=%.2e | %.2f it/s",
                step, max_steps, avg_loss, avg_l1, avg_lap, avg_ssim, avg_grad, cur_lr, its,
            )

        if step % eval_every == 0 or step == max_steps:
            val_m = evaluate_flownet_on_val(flownet, val_items, device, k_min, k_span)
            writer.add_scalar("val/rmse_k", val_m["rmse"], step)
            writer.add_scalar("val/mae_k", val_m["mae"], step)
            writer.add_scalar("val/psnr_db", val_m["psnr_db"], step)
            writer.add_scalar("val/ssim", val_m["ssim"], step)
            if val_m["cold_pixel_rmse"] is not None:
                writer.add_scalar("val/cold_pixel_rmse_k", val_m["cold_pixel_rmse"], step)
            writer.add_scalar("val/sharpness_ratio", val_m["sharpness_ratio"], step)
            if val_m["laplacian_var_ratio"] is not None:
                writer.add_scalar("val/laplacian_var_ratio", val_m["laplacian_var_ratio"], step)
            writer.add_scalar("val/composite", val_m["composite"], step)
            # Horizontal reference lines
            writer.add_scalar("ref/farneback_rmse_k", ref_fb["rmse"], step)
            writer.add_scalar("ref/pretrained_rife_rmse_k", ref_rife["rmse"], step)
            writer.add_scalar("ref/farneback_ssim", ref_fb["ssim"], step)
            writer.add_scalar("ref/pretrained_rife_ssim", ref_rife["ssim"], step)

            improved_rmse = val_m["rmse"] < best_val_rmse
            improved_comp = val_m["composite"] < best_composite
            if improved_rmse:
                best_val_rmse = val_m["rmse"]
                _save_checkpoint(
                    ckpt_dir / "best_rmse.pth", flownet, optimizer, scheduler,
                    step, best_val_rmse, no_improve_evals, rife_cfg, best_composite=best_composite, grad_w=float(grad_w),
                )
                if grad_target_ratio <= 0.0:
                    _save_checkpoint(
                        ckpt_dir / "best.pth", flownet, optimizer, scheduler,
                        step, best_val_rmse, no_improve_evals, rife_cfg, best_composite=best_composite, grad_w=float(grad_w),
                    )
            if improved_comp:
                best_composite = val_m["composite"]
                _save_checkpoint(
                    ckpt_dir / "best_composite.pth", flownet, optimizer, scheduler,
                    step, best_val_rmse, no_improve_evals, rife_cfg, best_composite=best_composite, grad_w=float(grad_w),
                )

            if (improved_comp if grad_target_ratio > 0.0 else improved_rmse):
                no_improve_evals = 0
            else:
                no_improve_evals += 1

            _save_checkpoint(
                ckpt_dir / "latest.pth", flownet, optimizer, scheduler,
                step, best_val_rmse, no_improve_evals, rife_cfg, best_composite=best_composite, grad_w=float(grad_w),
            )
            logger.info(
                "VAL @ step %d | RMSE=%.3f K (best=%.3f, ref_RIFE=%.3f) | ColdRMSE=%.3f K | "
                "SSIM=%.4f | Sharp=%.3f | LapVar=%.3f | Comp=%.3f (best=%.3f) | no_improve=%d/%d",
                step, val_m["rmse"], best_val_rmse, ref_rife["rmse"],
                val_m["cold_pixel_rmse"] if val_m["cold_pixel_rmse"] is not None else float("nan"),
                val_m["ssim"], val_m["sharpness_ratio"],
                val_m["laplacian_var_ratio"] if val_m["laplacian_var_ratio"] is not None else float("nan"),
                val_m["composite"], best_composite, no_improve_evals, patience_evals,
            )

            if no_improve_evals >= patience_evals:
                logger.info("Early stopping: monitored val metric did not improve for %d evaluations.", patience_evals)
                break

        if args.hours > 0 and (time.time() - t_start_wall) >= args.hours * 3600.0:
            _save_checkpoint(
                ckpt_dir / "latest.pth", flownet, optimizer, scheduler,
                step, best_val_rmse, no_improve_evals, rife_cfg, best_composite=best_composite, grad_w=float(grad_w),
            )
            logger.info("Reached wall-clock budget of %.2f hours at step %d. Saved latest.pth.", args.hours, step)
            break

    writer.close()
    logger.info("Training finished. Best composite: %s | Best RMSE: %s", ckpt_dir / "best_composite.pth", ckpt_dir / "best_rmse.pth")


if __name__ == "__main__":
    main()
