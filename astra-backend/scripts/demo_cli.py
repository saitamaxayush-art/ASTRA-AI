"""
Offline Demo CLI for ASTRA Backend
==================================
File: scripts/demo_cli.py

Runs a full Kelvin reconstruction for a scene and region and prints a metrics
table to stdout, allowing the backend to be demoed without a frontend or internet.
"""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.data.dataset_v2 import list_scenes
from app.processing.methods import get_method_registry
from app.processing.reconstruction_service import reconstruct_region


def main() -> None:
    parser = argparse.ArgumentParser(description="ASTRA Offline Kelvin Reconstruction Demo CLI")
    parser.add_argument("--scene-id", type=str, default=None, help="Scene ID (defaults to first available scene)")
    parser.add_argument("--t0-scan", type=int, default=0, help="Start scan index (default: 0)")
    parser.add_argument("--t1-scan", type=int, default=3, help="End scan index (default: 3)")
    parser.add_argument("--bbox", type=int, nargs=4, default=[3304, 3304, 3816, 3816], metavar=("Y0", "X0", "Y1", "X1"))
    parser.add_argument("--methods", type=str, nargs="+", default=None, help="Methods to run (default: all ready)")
    parser.add_argument("--t-values", type=float, nargs="+", default=[1.0 / 3.0, 2.0 / 3.0], help="t values in [0, 1]")
    args = parser.parse_args()

    scenes = list_scenes("data/raw")
    if not scenes:
        raise RuntimeError("No scenes available in data/raw/manifest.json")

    scene_id = args.scene_id or scenes[0]["scene_id"]
    reg = get_method_registry()
    methods = args.methods or [m.name for m in reg.ready_methods()]

    resp = reconstruct_region(
        scene_id=scene_id,
        t0_scan=args.t0_scan,
        t1_scan=args.t1_scan,
        bbox=tuple(args.bbox),
        methods=methods,
        t_values=args.t_values,
        data_dir="data/raw",
        include_png=False,
    )

    print("\n" + "=" * 92)
    print(f" ASTRA OFFLINE DEMO | Scene: {resp['scene_id']} | Scans: {args.t0_scan}->{args.t1_scan} | BBox: {resp['bbox']}")
    print(f" Units: {resp['units']} | Range: {resp['data_range_kelvin']} | Region: {resp['region_size']}")
    print("=" * 92)
    print(f"{'Method':<12} {'t':>7} {'MSE':>9} {'MAE':>8} {'PSNR(dB)':>9} {'SSIM':>8} {'Spearman':>9} {'Cached':>7}")
    print("-" * 92)

    for item in resp["results"]:
        m = item["metrics"]
        mse_s = f"{m['mse']:.3f}" if m["mse"] is not None else "null"
        mae_s = f"{m['mae']:.3f}" if m["mae"] is not None else "null"
        psnr_s = f"{m['psnr_db']:.3f}" if m["psnr_db"] is not None else "null"
        ssim_s = f"{m['ssim']:.4f}" if m["ssim"] is not None else "null"
        sp = item["spearman_confidence_error"]
        sp_s = f"{sp:.4f}" if sp is not None else "null"
        print(
            f"{item['method']:<12} {item['t']:>7.4f} {mse_s:>9} {mae_s:>8} {psnr_s:>9} {ssim_s:>8} {sp_s:>9} {str(item['cached']):>7}"
        )
    print("=" * 92)


if __name__ == "__main__":
    main()
