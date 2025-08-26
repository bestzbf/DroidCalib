# 文件名：export_depth_png.py
import os, glob
import numpy as np
import cv2

IN_DIR  = "/home/zbf/Desktop/3DGS_Media/DroidCalib_/output/dep_new"       # 绝对深度（米）.npy
OUT_DIR = "/home/zbf/16t/e/重建3D数据/医学/1new_data/stereo6/dep_gs_ni"    # 输出 16-bit PNG（逆深度）
os.makedirs(OUT_DIR, exist_ok=True)

SCALE_INV_M_TO_U16 = 10000.0  # 1/m -> 缩放到 uint16；可按需要调整范围

paths = sorted(glob.glob(os.path.join(IN_DIR, "*.npy")))
print(f"found {len(paths)} npy files")

for i, p in enumerate(paths):
    d = np.load(p).astype(np.float32)  # 米

    # 非法/无效置 0
    valid = np.isfinite(d) & (d > 0)
    d_u16 = np.zeros_like(d, dtype=np.uint16)

    # 计算逆深度并缩放到 uint16，溢出截断
    inv_d = 1.0 / d[valid]
    print(d[valid].max(),d[valid].min())
    inv_scaled = inv_d * SCALE_INV_M_TO_U16
    print(d[valid].max(),d[valid].min())

    inv_scaled = np.clip(inv_scaled, 0, 65535)
    d_u16[valid] = inv_scaled.astype(np.uint16)

    base = os.path.splitext(os.path.basename(p))[0]
    cv2.imwrite(os.path.join(OUT_DIR, f"{base}.png"), d_u16)

    if i % 20 == 0:
        print(f"[{i}/{len(paths)}] {base}.png")

print("done:", OUT_DIR)