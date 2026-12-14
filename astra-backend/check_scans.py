import glob, os
import numpy as np

root = r"D:\EDI\astra-backend\data\raw"
print("scan | valid_frac | min_K | p0.1 | p99.9 | max_K | n>335K")
for f in sorted(glob.glob(os.path.join(root, "*", "*.npz"))):
    z = np.load(f)
    arrs = [z[k] for k in z.files if z[k].dtype == np.uint16 and z[k].ndim == 2]
    if not arrs:
        print(os.path.basename(f), "no 2D uint16 array"); continue
    a = arrs[0]
    m = a > 0
    k = a[m].astype(np.float32) / 100.0 + 150.0
    p = np.percentile(k, [0.1, 99.9])
    name = os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)[:8]
    flag = "  <-- CHECK" if (k.min() < 150 or k.max() > 335 or m.mean() < 0.70) else ""
    print(f"{name} | {m.mean():.3f} | {k.min():.1f} | {p[0]:.1f} | {p[1]:.1f} | {k.max():.1f} | {(k > 335).sum()}{flag}")