# 文件名：export_depth_png.py
import os, glob
import numpy as np
import cv2

IN_DIR  = "/home/zbf/Desktop/3DGS_Media/DroidCalib_/output/dep_new"       # 绝对深度（米）.npy
OUT_DIR = "/home/zbf/Desktop/3DGS_Media/DroidCalib_/output/dep_gs_ni"    # 输出 16-bit PNG
os.makedirs(OUT_DIR, exist_ok=True)

SCALE_M_TO_U16 = 10000.0  # m -> mm，常用，深度上限≈65.535m；如需更大范围，可改 500.0 或 100.0

paths = sorted(glob.glob(os.path.join(IN_DIR, "*.npy")))
print(f"found {len(paths)} npy files")

for i, p in enumerate(paths):
    d = np.load(p).astype(np.float32)  # 米

    print(d.max())
    # 非法/无效置 0
    valid = np.isfinite(d) & (d > 0)
    d_u16 = np.zeros_like(d, dtype=np.uint16)

    # 按比例缩放到 uint16，溢出截断
    d_scaled = d[valid] * SCALE_M_TO_U16
    d_scaled = np.clip(d_scaled, 0, 65535)
    d_u16[valid] = d_scaled.astype(np.uint16)
    print(d_u16.max(),d_u16.min())

    base = os.path.splitext(os.path.basename(p))[0]
    cv2.imwrite(os.path.join(OUT_DIR, f"{base}.png"), d_u16)

    if i % 20 == 0:
        print(f"[{i}/{len(paths)}] {base}.png")

print("done:", OUT_DIR)