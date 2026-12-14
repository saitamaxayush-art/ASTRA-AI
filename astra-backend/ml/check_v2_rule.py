"""
Apply the frozen v2 Selection Rule (ml/runs/v2_selection_rule.md) on VAL results.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Check v2 candidates against ml/runs/v2_selection_rule.md")
    parser.add_argument("--eval-json", type=str, default="ml/results/eval_val_v2.json")
    args = parser.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    by_gap = data["summary_by_method_and_gap"]
    paired = {(p["method_a"], p["method_b"]): p for p in data.get("paired_comparisons", [])}

    v1 = by_gap["rife_astra"]
    gaps = ("20_min", "30_min", "60_min")

    print("\n=== v2 Selection Rule Checklist (VAL only) ===")
    print(f"{'Rule Item':<42} | {'rife_astra_v2a':<28} | {'rife_astra_v2b':<28}")
    print("-" * 104)

    winners = []
    for cand in ("rife_astra_v2a", "rife_astra_v2b"):
        if cand not in by_gap:
            print(f"Candidate {cand} missing from {args.eval_json}")
            return

    def _eval_cand(cand: str):
        c = by_gap[cand]
        a_ok = all(c[g]["rmse"]["mean"] <= v1[g]["rmse"]["mean"] + 0.10 for g in gaps)
        b_ok = all(c[g]["cold_pixel_rmse"]["mean"] <= v1[g]["cold_pixel_rmse"]["mean"] + 0.10 for g in gaps)
        c_ok = all(c[g]["sharpness_ratio"]["mean"] >= v1[g]["sharpness_ratio"]["mean"] + 0.05 for g in ("30_min", "60_min"))
        d_ok = all(c[g]["laplacian_var_ratio"]["mean"] > v1[g]["laplacian_var_ratio"]["mean"] for g in gaps)
        p_fb = paired.get((cand, "farneback_bi"))
        e_ok = bool(p_fb and p_fb["ci_95_high_k"] < 0.0)
        return {
            "a": (a_ok, "/".join(f"{c[g]['rmse']['mean']:.2f}" for g in gaps)),
            "b": (b_ok, "/".join(f"{c[g]['cold_pixel_rmse']['mean']:.2f}" for g in gaps)),
            "c": (c_ok, "/".join(f"{c[g]['sharpness_ratio']['mean']:.3f}" for g in ("30_min", "60_min"))),
            "d": (d_ok, "/".join(f"{c[g]['laplacian_var_ratio']['mean']:.3f}" for g in gaps)),
            "e": (e_ok, f"[{p_fb['ci_95_low_k']:+.3f},{p_fb['ci_95_high_k']:+.3f}]" if p_fb else "N/A"),
            "all_auto": a_ok and b_ok and c_ok and d_ok and e_ok,
            "rmse_30": c["30_min"]["rmse"]["mean"],
        }

    r2a = _eval_cand("rife_astra_v2a")
    r2b = _eval_cand("rife_astra_v2b")
    rows = [
        ("a) RMSE <= v1 + 0.10 K (20/30/60)", "a"),
        ("b) Cold RMSE <= v1 + 0.10 K (20/30/60)", "b"),
        ("c) Sharpness >= v1 + 0.05 (30/60)", "c"),
        ("d) LapVarRatio > v1 (20/30/60)", "d"),
        ("e) 95% CI vs farneback_bi < 0", "e"),
    ]
    for label, key in rows:
        s_a = f"{'PASS' if r2a[key][0] else 'FAIL'} ({r2a[key][1]})"
        s_b = f"{'PASS' if r2b[key][0] else 'FAIL'} ({r2b[key][1]})"
        print(f"{label:<42} | {s_a:<28} | {s_b:<28}")
    print(f"{'f) 6 VAL strips visually clean':<42} | {'INSPECT val_strips_v2/':<28} | {'INSPECT val_strips_v2/':<28}")

    if r2a["all_auto"]:
        winners.append((r2a["rmse_30"], "rife_astra_v2a"))
    if r2b["all_auto"]:
        winners.append((r2b["rmse_30"], "rife_astra_v2b"))

    print("-" * 104)
    if winners:
        winners.sort()
        print(f"RESULT (pending item f visual strip check): {winners[0][1]} passes automated rules (30_min RMSE={winners[0][0]:.3f} K).")
    else:
        print("RESULT: Neither v2a nor v2b passed rules a-e -> v1 (rife_astra) STAYS; v2 is a negative result.")


if __name__ == "__main__":
    main()
