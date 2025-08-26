# 文件名：viz_depth_anything.py
import os
import glob
import numpy as np
import cv2

IN_DIR = "/home/zbf/Desktop/3DGS_Media/DroidCalib_/output/dep_new"
OUT_DIR = "/home/zbf/Desktop/3DGS_Media/DroidCalib_/output/depth_anything_img_new"
PERCENT = (5, 95)  # 分位裁剪，调小范围对比更强，如(2,98)/(10,90)
USE_LOG = False    # 如远近跨度极大，可改为 True 启用对数压缩

os.makedirs(OUT_DIR, exist_ok=True)
paths = sorted(glob.glob(os.path.join(IN_DIR, "*.npy")))
print(f"Found {len(paths)} npy files.")

def colorize_depth(depth, percent=(5,95), use_log=False):
    # depth: HxW，单位任意，假定越大越远
    depth = np.squeeze(depth)
    if depth.ndim != 2:
        raise ValueError(f"Depth must be 2D after squeeze, got shape {depth.shape}")

    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype=np.uint8)

    d = 1.0/depth.copy()
    d_valid = d[valid]

    vmin, vmax = np.percentile(d_valid, percent)
    vmin, vmax = float(vmin), float(vmax)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = d_valid.min(), d_valid.max()
        if vmax <= vmin:
            vmax = vmin + 1e-6

    d_clip = np.clip(d, vmin, vmax)

    if use_log:
        d_clip = np.log(d_clip + 1e-6)
        vmin, vmax = np.log(vmin + 1e-6), np.log(vmax + 1e-6)

    d_norm = (d_clip - vmin) / (vmax - vmin + 1e-12)
    img8 = (d_norm * 255).astype(np.uint8)

    try:
        color = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
    except Exception:
        color = cv2.applyColorMap(img8, cv2.COLORMAP_INFERNO)

    color[~valid] = (0, 0, 0)
    return color

for i, p in enumerate(paths):
    try:
        depth = np.load(p)
        color = colorize_depth(depth, percent=PERCENT, use_log=USE_LOG)
        base = os.path.splitext(os.path.basename(p))[0]
        out_path = os.path.join(OUT_DIR, f"{base}.png")
        cv2.imwrite(out_path, color)
        if i % 20 == 0:
            print(f"[{i}/{len(paths)}] {base}.png")
    except Exception as e:
        print(f"Failed on {p}: {e}")

print("Done.")
