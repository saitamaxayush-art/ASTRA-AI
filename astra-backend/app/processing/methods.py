"""
Unified Temporal Reconstruction Method Interface & Registry (Kelvin float32)
===========================================================================
File: app/processing/methods.py

Every reconstruction method implements:
    reconstruct(f0: np.ndarray, f1: np.ndarray, t: float) -> np.ndarray
taking float32 Kelvin frames (H, W) and returning a float32 Kelvin frame (H, W).
`reconstruct_with_metadata(f0, f1, t)` also returns execution metadata (e.g.
whether RAFT downscaled internally for memory).
"""

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


def get_astra_device() -> torch.device:
    """
    Resolve torch device from ASTRA_DEVICE env var ('cuda' or 'cpu', default 'cuda').
    Falls back to CPU if 'cuda' is requested but torch.cuda.is_available() is False.
    """
    pref = os.environ.get("ASTRA_DEVICE", "cuda").strip().lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

from app.processing.direct_synthesis_model import DirectSynthesisUNet
from app.processing.optical_flow import (
    compute_farneback_flow,
    compute_raft_flow,
    warp_frame_forward,
)
from app.processing.refinement_model import PatchRefinementUNet

REFINEMENT_CKPT_PATH = Path("checkpoints/best_refinement_model.pth")
DIRECT_SYNTHESIS_CKPT_PATH = Path("checkpoints/best_direct_synthesis_model.pth")
RIFE_ASTRA_CKPT_PATH = Path("ml/checkpoints/rife_ft_v425/best.pth")
RIFE_FT_CONFIG_PATH = Path("ml/configs/rife_ft.yaml")
TRAIN_SPLIT_PATH = Path("ml/splits/train.json")

RIFE_CONFIG: Dict[str, Any] = {
    "version": "4.25",
    "repo_dir": Path("ml/third_party/rife"),
    "weights_dir": Path("ml/third_party/rife/train_log"),
    "kelvin_min": 170.0,
    "kelvin_max": 340.0,
    "kelvin_span": 170.0,
    "pad_multiple": 64,
    "scale": 1.0,
    "dtype": "float32",
}


def _joint_kelvin_bounds(f0: np.ndarray, f1: np.ndarray) -> Tuple[float, float]:
    valid0 = f0[~np.isnan(f0)]
    valid1 = f1[~np.isnan(f1)]
    if valid0.size == 0 and valid1.size == 0:
        return 180.0, 320.0
    lo = float(min(np.min(valid0) if valid0.size else np.inf, np.min(valid1) if valid1.size else np.inf))
    hi = float(max(np.max(valid0) if valid0.size else -np.inf, np.max(valid1) if valid1.size else -np.inf))
    if hi - lo < 1e-6:
        hi = lo + 1.0
    return lo, hi


def _kelvin_to_u8(arr: np.ndarray, k_min: float, k_max: float) -> np.ndarray:
    norm = np.zeros_like(arr, dtype=np.float32)
    valid = ~np.isnan(arr)
    norm[valid] = np.clip((arr[valid] - k_min) / (k_max - k_min), 0.0, 1.0)
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)


def _fill_nans(arr: np.ndarray, fill_val: float) -> np.ndarray:
    return np.where(np.isnan(arr), np.float32(fill_val), arr).astype(np.float32)


class ReconstructionMethod(ABC):
    id: str
    name: str
    description: str
    kind: str  # baseline | classical | pretrained | trained
    status: str  # ready | planned | training | legacy
    notes: str
    model_version: str = "1.0"

    @abstractmethod
    def reconstruct_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray, t: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reconstruct intermediate float32 Kelvin frame and return (frame, metadata)."""

    def reconstruct(self, f0: np.ndarray, f1: np.ndarray, t: float) -> np.ndarray:
        frame, _ = self.reconstruct_with_metadata(f0, f1, t)
        return frame

    def info(self) -> Dict[str, str]:
        return {
            "id": getattr(self, "id", self.name),
            "name": self.name,
            "description": self.description,
            "kind": self.kind,
            "status": self.status,
            "notes": self.notes,
        }


class LinearMethod(ReconstructionMethod):
    id = "linear"
    name = "linear"
    description = "Linear pixel cross-dissolve between T0 and T1 in Kelvin."
    kind = "baseline"
    status = "ready"
    notes = "Native resolution, no motion compensation."

    def reconstruct_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray, t: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        f0_f = f0.astype(np.float32)
        f1_f = f1.astype(np.float32)
        out = ((1.0 - float(t)) * f0_f + float(t) * f1_f).astype(np.float32)
        return out, {"downscaled": False, "native_shape": list(f0.shape[:2])}


def _bidirectional_warp_and_blend(
    f0: np.ndarray,
    f1: np.ndarray,
    t: float,
    f01: np.ndarray,
    f10: np.ndarray,
    fill_val: float,
    fb_scale_px: float = 4.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Bidirectional flow warp from both T0 and T1 toward t, blended with
    linear fallback where forward-backward flow consistency is poor.
    """
    f0_filled = _fill_nans(f0, fill_val)
    f1_filled = _fill_nans(f1, fill_val)
    t_f = float(t)

    w0 = warp_frame_forward(f0_filled, f01, t=t_f).astype(np.float32)
    w1 = warp_frame_forward(f1_filled, f10, t=(1.0 - t_f)).astype(np.float32)

    h, w = f0.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    f10_at_f01 = cv2.remap(
        f10,
        (grid_x + f01[..., 0]).astype(np.float32),
        (grid_y + f01[..., 1]).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    fb_err = np.sqrt((f01[..., 0] + f10_at_f01[..., 0]) ** 2 + (f01[..., 1] + f10_at_f01[..., 1]) ** 2)
    alpha = np.exp(-fb_err / float(fb_scale_px)).astype(np.float32)

    blend_bi = (1.0 - t_f) * w0 + t_f * w1
    linear = (1.0 - t_f) * f0_filled + t_f * f1_filled
    out = (alpha * blend_bi + (1.0 - alpha) * linear).astype(np.float32)

    invalid = np.isnan(f0) & np.isnan(f1)
    if np.any(invalid):
        out[invalid] = np.nan

    return out, {
        "bidirectional": True,
        "mean_fb_consistency_px": float(np.mean(fb_err)),
        "mean_blend_alpha": float(np.mean(alpha)),
    }


class FarnebackMethod(ReconstructionMethod):
    id = "farneback"
    name = "farneback"
    description = "Classical Farneback dense optical flow (one-sided warp from T0 only) in Kelvin."
    kind = "classical"
    status = "ready"
    notes = "One-sided: computes F01 on jointly normalized 8-bit view, warps native float32 Kelvin T0 only."

    def compute_flow_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        k_min, k_max = _joint_kelvin_bounds(f0, f1)
        u0 = _kelvin_to_u8(f0, k_min, k_max)
        u1 = _kelvin_to_u8(f1, k_min, k_max)
        flow = compute_farneback_flow(u0, u1)
        return flow, {"downscaled": False, "native_shape": list(f0.shape[:2]), "one_sided": True}

    def reconstruct_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray, t: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        k_min, _ = _joint_kelvin_bounds(f0, f1)
        flow, meta = self.compute_flow_with_metadata(f0, f1)
        f0_filled = _fill_nans(f0, k_min)
        warped = warp_frame_forward(f0_filled, flow, t=float(t)).astype(np.float32)
        invalid = np.isnan(f0) & np.isnan(f1)
        if np.any(invalid):
            warped[invalid] = np.nan
        return warped, meta


class FarnebackBiMethod(ReconstructionMethod):
    id = "farneback_bi"
    name = "farneback_bi"
    description = "Bidirectional Farneback optical flow (F01 + F10, TRAIN-tuned) with consistency-weighted linear fallback in Kelvin."
    kind = "classical"
    status = "ready"
    notes = "TRAIN-tuned (levels=4, winsize=21, poly_n=5, iterations=5); warps both T0 and T1 and falls back to linear where FB consistency is poor."

    # Tuned on TRAIN-split days only (ml/splits/train.json)
    FARNEBACK_PARAMS = {"levels": 4, "winsize": 21, "poly_n": 5, "poly_sigma": 1.2, "iterations": 5}

    def compute_flow_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        k_min, k_max = _joint_kelvin_bounds(f0, f1)
        u0 = _kelvin_to_u8(f0, k_min, k_max)
        u1 = _kelvin_to_u8(f1, k_min, k_max)
        f01 = compute_farneback_flow(u0, u1, **self.FARNEBACK_PARAMS)
        return f01, {"downscaled": False, "native_shape": list(f0.shape[:2]), "farneback_params": self.FARNEBACK_PARAMS}

    def reconstruct_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray, t: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        k_min, k_max = _joint_kelvin_bounds(f0, f1)
        u0 = _kelvin_to_u8(f0, k_min, k_max)
        u1 = _kelvin_to_u8(f1, k_min, k_max)
        f01 = compute_farneback_flow(u0, u1, **self.FARNEBACK_PARAMS)
        f10 = compute_farneback_flow(u1, u0, **self.FARNEBACK_PARAMS)
        out, bi_meta = _bidirectional_warp_and_blend(f0, f1, t, f01, f10, fill_val=k_min)
        bi_meta.update({"downscaled": False, "native_shape": list(f0.shape[:2]), "farneback_params": self.FARNEBACK_PARAMS})
        return out, bi_meta


class RaftMethod(ReconstructionMethod):
    id = "raft"
    name = "raft"
    description = "Pretrained torchvision raft_small optical flow (one-sided warp from T0 only) in Kelvin."
    kind = "pretrained"
    status = "ready"
    notes = "One-sided: warps T0 only using F01; downscales internally if max(H, W) > 1024."

    def __init__(self, max_size: int = 1024):
        self.max_size = max_size

    def _compute_flow_with_meta(
        self, f0: np.ndarray, f1: np.ndarray, k_min: float, k_max: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        h, w = f0.shape[:2]
        downscaled = max(h, w) > self.max_size
        scale = self.max_size / float(max(h, w)) if downscaled else 1.0
        internal_shape = (
            [max(8, int(h * scale)), max(8, int(w * scale))] if downscaled else [h, w]
        )
        u0 = _kelvin_to_u8(f0, k_min, k_max)
        u1 = _kelvin_to_u8(f1, k_min, k_max)
        flow = compute_raft_flow(u0, u1, max_size=self.max_size, device=str(get_astra_device()))
        meta = {
            "downscaled": downscaled,
            "native_shape": [h, w],
            "internal_shape": internal_shape,
            "scale_factor": round(scale, 6),
        }
        return flow, meta

    def compute_flow_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        k_min, k_max = _joint_kelvin_bounds(f0, f1)
        return self._compute_flow_with_meta(f0, f1, k_min, k_max)

    def reconstruct_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray, t: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        k_min, k_max = _joint_kelvin_bounds(f0, f1)
        flow, meta = self._compute_flow_with_meta(f0, f1, k_min, k_max)
        f0_filled = _fill_nans(f0, k_min)
        warped = warp_frame_forward(f0_filled, flow, t=float(t)).astype(np.float32)
        invalid = np.isnan(f0) & np.isnan(f1)
        if np.any(invalid):
            warped[invalid] = np.nan
        return warped, meta


class RaftBiMethod(RaftMethod):
    id = "raft_bi"
    name = "raft_bi"
    description = "Bidirectional pretrained raft_small optical flow (F01 + F10) with consistency-weighted linear fallback in Kelvin."
    kind = "pretrained"
    status = "ready"
    notes = "Warps both T0 and T1 toward t and falls back toward linear blend where FB consistency is poor."

    def reconstruct_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray, t: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        k_min, k_max = _joint_kelvin_bounds(f0, f1)
        f01, meta = self._compute_flow_with_meta(f0, f1, k_min, k_max)
        f10, _ = self._compute_flow_with_meta(f1, f0, k_min, k_max)
        out, bi_meta = _bidirectional_warp_and_blend(f0, f1, t, f01, f10, fill_val=k_min)
        meta.update(bi_meta)
        return out, meta


class RaftRefinedMethod(RaftMethod):
    id = "raft_refined"
    name = "raft_refined"
    description = "RAFT optical flow warp followed by trained PatchRefinementUNet."
    kind = "trained"
    status = "legacy"
    notes = (
        "trained on per-scan-normalized 8-bit data; normalization constants not stored; "
        "not compatible with Kelvin crops."
    )
    model_version = "legacy-patch-unet-v1"

    def __init__(self, checkpoint_path: Path = REFINEMENT_CKPT_PATH, max_size: int = 1024):
        super().__init__(max_size=max_size)
        self.checkpoint_path = checkpoint_path

    def reconstruct_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray, t: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        raise ValueError(
            f"Method '{self.name}' is legacy ({self.notes}) and cannot run on Kelvin data."
        )


class DirectSynthesisMethod(ReconstructionMethod):
    id = "direct_synthesis"
    name = "direct_synthesis"
    description = "DirectSynthesisUNet conditioned on T0, T1, and Farneback flow."
    kind = "trained"
    status = "legacy"
    notes = (
        "trained on per-scan-normalized 8-bit data; normalization constants not stored; "
        "not compatible with Kelvin crops."
    )
    model_version = "legacy-direct-unet-v1"

    def __init__(self, checkpoint_path: Path = DIRECT_SYNTHESIS_CKPT_PATH):
        self.checkpoint_path = checkpoint_path

    def reconstruct_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray, t: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        raise ValueError(
            f"Method '{self.name}' is legacy ({self.notes}) and cannot run on Kelvin data."
        )


class RifeMethod(ReconstructionMethod):
    id = "rife"
    name = "rife"
    description = "Pretrained Practical-RIFE v4.25 video frame interpolation in Kelvin (fp32)."
    kind = "pretrained"
    model_version = f"practical-rife-{RIFE_CONFIG['version']}"

    def __init__(self, config: Optional[Dict[str, Any]] = None, checkpoint_path: Optional[Path] = None):
        self.cfg = dict(config or RIFE_CONFIG)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._model = None
        self._device = get_astra_device()
        self.status = "planned"
        self.notes = "Practical-RIFE weights not loaded."
        self._load_rife()

    def _load_rife(self) -> None:
        import sys

        repo_dir = Path(self.cfg["repo_dir"]).resolve()
        weights_dir = Path(self.cfg["weights_dir"]).resolve()
        flownet_path = self.checkpoint_path if self.checkpoint_path is not None else (weights_dir / "flownet.pkl")
        if not repo_dir.exists() or not flownet_path.exists():
            self.status = "planned"
            self.notes = f"Missing Practical-RIFE repo or weights at {flownet_path}."
            return

        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        from train_log.RIFE_HDv3 import Model as RifeModel

        rife_model = RifeModel()
        raw_obj = torch.load(str(flownet_path), map_location=self._device, weights_only=False)
        state = raw_obj["model_state_dict"] if isinstance(raw_obj, dict) and "model_state_dict" in raw_obj else raw_obj
        clean_state = {k.replace("module.", ""): v for k, v in state.items()}
        rife_model.flownet.load_state_dict(clean_state, strict=False)
        rife_model.flownet.to(self._device).float()
        rife_model.eval()

        self._model = rife_model
        self.status = "ready"
        if self.checkpoint_path is not None:
            self.kind = "trained"
            self.model_version = f"rife-ft-{self.checkpoint_path.stem}"
        self.notes = (
            f"Loaded Practical-RIFE v{self.cfg['version']} ({flownet_path.name}) in fp32 on {self._device}; "
            f"fixed range {self.cfg['kelvin_min']}-{self.cfg['kelvin_max']} K, pad multiple {self.cfg['pad_multiple']}."
        )

    def reconstruct_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray, t: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if self.status not in ("ready", "candidate") or self._model is None:
            raise RuntimeError(f"Method '{self.name}' is not ready: {self.notes}")

        target_dev = get_astra_device()
        if target_dev != self._device:
            self._device = target_dev
            self._model.flownet.to(self._device).float()

        k_min = float(self.cfg["kelvin_min"])
        k_span = float(self.cfg["kelvin_span"])
        pad_mult = int(self.cfg["pad_multiple"])

        f0_clean = np.where(np.isnan(f0), np.float32(k_min), f0).astype(np.float32)
        f1_clean = np.where(np.isnan(f1), np.float32(k_min), f1).astype(np.float32)

        n0 = np.clip((f0_clean - k_min) / k_span, 0.0, 1.0).astype(np.float32)
        n1 = np.clip((f1_clean - k_min) / k_span, 0.0, 1.0).astype(np.float32)

        h, w = n0.shape[:2]
        ph = ((h - 1) // pad_mult + 1) * pad_mult
        pw = ((w - 1) // pad_mult + 1) * pad_mult
        pad_bottom = ph - h
        pad_right = pw - w

        t0 = torch.from_numpy(n0).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(device=self._device, dtype=torch.float32)
        t1 = torch.from_numpy(n1).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(device=self._device, dtype=torch.float32)
        if pad_bottom > 0 or pad_right > 0:
            t0 = torch.nn.functional.pad(t0, (0, pad_right, 0, pad_bottom))
            t1 = torch.nn.functional.pad(t1, (0, pad_right, 0, pad_bottom))

        with torch.no_grad():
            merged = self._model.inference(t0, t1, timestep=float(t), scale=float(self.cfg["scale"]))
            out_gray = merged[:, :, :h, :w].mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)

        out_kelvin = (np.clip(out_gray, 0.0, 1.0) * k_span + k_min).astype(np.float32)
        invalid = np.isnan(f0) & np.isnan(f1)
        if np.any(invalid):
            out_kelvin[invalid] = np.nan

        return out_kelvin, {
            "downscaled": False,
            "native_shape": [h, w],
            "padded_shape": [ph, pw],
            "device": str(self._device),
            "dtype": self.cfg["dtype"],
            "rife_version": self.cfg["version"],
        }


class RifeAstraMethod(RifeMethod):
    id = "rife_astra"
    name = "rife_astra"
    description = "Fine-tuned Practical-RIFE v4.25 on 31 GOES-16 Kelvin training days (student-only, fp32)."
    kind = "trained"

    def __init__(
        self,
        checkpoint_path: Path = RIFE_ASTRA_CKPT_PATH,
        config_path: Path = RIFE_FT_CONFIG_PATH,
        train_split_path: Path = TRAIN_SPLIT_PATH,
    ):
        self.training_days: Optional[int] = None
        self.training_config: Optional[Dict[str, Any]] = None
        self.checkpoint_step: Optional[int] = None
        self.best_val_rmse_k: Optional[float] = None

        if train_split_path.exists():
            try:
                import json as _json
                with open(train_split_path, "r", encoding="utf-8") as sf:
                    self.training_days = int(_json.load(sf).get("n_days", 0))
            except Exception:
                pass

        if config_path.exists():
            try:
                import yaml as _yaml
                with open(config_path, "r", encoding="utf-8") as cf:
                    self.training_config = _yaml.safe_load(cf)
            except Exception:
                pass

        cfg = dict(RIFE_CONFIG)
        if checkpoint_path.exists():
            try:
                ck = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
                cfg["version"] = str(ck.get("rife_version", cfg["version"]))
                cfg["kelvin_min"] = float(ck.get("kelvin_min", cfg["kelvin_min"]))
                cfg["kelvin_max"] = float(ck.get("kelvin_max", cfg["kelvin_max"]))
                cfg["kelvin_span"] = float(ck.get("kelvin_span", cfg["kelvin_span"]))
                cfg["pad_multiple"] = int(ck.get("pad_multiple", cfg["pad_multiple"]))
                self.checkpoint_step = int(ck.get("step", 0))
                self.best_val_rmse_k = float(ck.get("best_val_rmse", 0.0))
            except Exception:
                pass

        super().__init__(config=cfg, checkpoint_path=checkpoint_path)
        self.id = "rife_astra"
        self.name = "rife_astra"
        self.kind = "trained"
        if self.status == "ready":
            self.model_version = f"rife-astra-v{self.cfg['version']}-step{self.checkpoint_step}"
            self.notes = (
                f"Fine-tuned RIFE v{self.cfg['version']} (step {self.checkpoint_step}, "
                f"val_rmse={self.best_val_rmse_k:.3f} K, {self.training_days} training days); "
                f"range {self.cfg['kelvin_min']}-{self.cfg['kelvin_max']} K on {self._device}."
            )

    def _extra_metadata(self) -> Dict[str, Any]:
        return {
            "rife_version": self.cfg["version"],
            "normalization": {
                "kelvin_min": self.cfg["kelvin_min"],
                "kelvin_max": self.cfg["kelvin_max"],
                "kelvin_span": self.cfg["kelvin_span"],
            },
            "training_days": self.training_days,
            "checkpoint_step": self.checkpoint_step,
            "best_val_rmse_k": self.best_val_rmse_k,
            "training_config": self.training_config,
        }

    def info(self) -> Dict[str, Any]:
        base = super().info()
        base.update(self._extra_metadata())
        return base

    def reconstruct_with_metadata(
        self, f0: np.ndarray, f1: np.ndarray, t: float
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        out, meta = super().reconstruct_with_metadata(f0, f1, t)
        meta.update(self._extra_metadata())
        return out, meta


class RifeAstraV2Method(RifeAstraMethod):
    def __init__(self, variant_id: str, checkpoint_path: Path, config_path: Path, description: str):
        super().__init__(checkpoint_path=checkpoint_path, config_path=config_path)
        self.id = variant_id
        self.name = variant_id
        self.description = description
        self.kind = "trained"
        self.status = "archived"
        if checkpoint_path.exists() and self.checkpoint_step is not None:
            self.model_version = f"{variant_id}-v{self.cfg['version']}-step{self.checkpoint_step}"
            self.notes = (
                f"Archived negative result ({variant_id}, best_composite step {self.checkpoint_step}, "
                f"val_rmse={self.best_val_rmse_k:.3f} K); v1 (rife_astra) remains active."
            )
        else:
            self.model_version = f"{variant_id}-untrained"
            self.notes = f"Archived candidate ({checkpoint_path}); v1 (rife_astra) remains active."


class MethodRegistry:
    def __init__(self) -> None:
        self._methods: Dict[str, ReconstructionMethod] = {}
        for m in (
            LinearMethod(),
            FarnebackMethod(),
            FarnebackBiMethod(),
            RaftMethod(),
            RaftBiMethod(),
            RaftRefinedMethod(),
            DirectSynthesisMethod(),
            RifeMethod(),
            RifeAstraMethod(),
            RifeAstraV2Method(
                variant_id="rife_astra_v2a",
                checkpoint_path=Path("ml/checkpoints/rife_astra_v2a/best_composite.pth"),
                config_path=Path("ml/configs/rife_v2a.yaml"),
                description="Candidate v2a: Practical-RIFE v4.25 fine-tuned with 0.5x L1 Sobel gradient loss (best_composite).",
            ),
            RifeAstraV2Method(
                variant_id="rife_astra_v2b",
                checkpoint_path=Path("ml/checkpoints/rife_astra_v2b/best_composite.pth"),
                config_path=Path("ml/configs/rife_v2b.yaml"),
                description="Candidate v2b: Practical-RIFE v4.25 fine-tuned with 1.5x L1 Sobel gradient loss (best_composite).",
            ),
        ):
            self.register(m)

    def register(self, method: ReconstructionMethod) -> None:
        self._methods[method.name] = method

    def get(self, name: str) -> ReconstructionMethod:
        key = name.lower().strip()
        if key not in self._methods:
            raise KeyError(f"Unknown method '{name}'. Available: {list(self._methods.keys())}")
        return self._methods[key]

    def list_methods(self, include_archived: bool = False) -> List[Dict[str, str]]:
        return [
            m.info()
            for m in self._methods.values()
            if include_archived or m.status != "archived"
        ]

    def ready_methods(self) -> List[ReconstructionMethod]:
        return [m for m in self._methods.values() if m.status == "ready"]


_REGISTRY: Optional[MethodRegistry] = None


def get_method_registry() -> MethodRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = MethodRegistry()
    return _REGISTRY
