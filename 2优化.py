# 文件名：scale_depth_anything_v3.py
import os, glob
import numpy as np
import cv2

DA_DIR   = "/home/zbf/Desktop/3DGS_Media/DroidCalib_/output/depth_anything"  # 相对逆深度（全帧）
SLAM_DIR = "/home/zbf/Desktop/3DGS_Media/DroidCalib_/output/dep_npy"         # 绝对深度（稀疏帧，3D堆叠）
OUT_DIR  = "/home/zbf/Desktop/3DGS_Media/DroidCalib_/output/dep_new"         # 输出绝对深度（全帧）
os.makedirs(OUT_DIR, exist_ok=True)

EPS = 1e-6
PRINT_EVERY = 10

def to_2d(a):
    a = np.asarray(a)
    a = np.squeeze(a)
    if a.ndim == 3 and 1 in a.shape:
        if a.shape[-1] == 1: a = a[..., 0]
        elif a.shape[0] == 1: a = a[0]
        elif a.shape[1] == 1: a = a[:, 0]
        a = np.squeeze(a)
    if a.ndim != 2:
        raise ValueError(f"期望2D深度，得到形状 {a.shape}")
    return a

def load_idx_map(folder):
    paths = sorted(glob.glob(os.path.join(folder, "*.npy")))
    mp = {}
    for p in paths:
        base = os.path.splitext(os.path.basename(p))[0]
        try:
            idx = int(base)
            mp[idx] = p
        except:
            pass
    return mp

def extract_slam_depth2d(arr, idx, idx_to_rank, total_slam):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        n = arr.shape[0]
        # 优先：按“该 idx 在 SLAM 索引里的排序位置”取切片
        if (idx in idx_to_rank) and (n == total_slam):
            return arr[idx_to_rank[idx], ...]
        # 次选：若只有1层
        if n == 1:
            return arr[0]
        # 回退：对第0维做中位数聚合
        return np.median(arr, axis=0)
    raise ValueError(f"无法从形状 {arr.shape} 中提取2D深度")

def robust_scale_per_frame(depth_abs_2d, inv_rel_2d):
    depth_abs = depth_abs_2d.astype(np.float32)
    inv_rel   = inv_rel_2d.astype(np.float32)
    if depth_abs.shape != inv_rel.shape:
        h, w = inv_rel.shape
        depth_abs = cv2.resize(depth_abs, (w, h), interpolation=cv2.INTER_AREA)
    m_valid = np.isfinite(depth_abs) & (depth_abs > 0) & np.isfinite(inv_rel) & (inv_rel > EPS)
    if not np.any(m_valid): return None
    k_pix = depth_abs[m_valid] * inv_rel[m_valid]
    if k_pix.size < 50: return None
    lo, hi = np.percentile(k_pix, (5, 95))
    k_pix = k_pix[(k_pix >= lo) & (k_pix <= hi)]
    if k_pix.size == 0: return None
    return float(np.median(k_pix))

def interp_scales(scales_dict, all_indices):
    if not scales_dict:
        return {i: 1.0 for i in all_indices}
    known = sorted(scales_dict.items())
    ks_idx = [i for i,_ in known]
    ks_val = [v for _,v in known]
    out = {}
    for i in all_indices:
        if i <= ks_idx[0]:
            out[i] = ks_val[0]
        elif i >= ks_idx[-1]:
            out[i] = ks_val[-1]
        else:
            rpos = np.searchsorted(ks_idx, i, side="right")
            il, ir = ks_idx[rpos-1], ks_idx[rpos]
            kl, kr = scales_dict[il], scales_dict[ir]
            t = (i - il) / max(ir - il, 1)
            out[i] = float((1-t)*kl + t*kr)
    return out

def main():
    da_map   = load_idx_map(DA_DIR)
    slam_map = load_idx_map(SLAM_DIR)
    if not da_map:   print("DepthAnything 目录为空"); return
    if not slam_map: print("SLAM dep_npy 目录为空"); return

    all_idxs = sorted(da_map.keys())
    slam_idxs = sorted(slam_map.keys())              # e.g. [0,2,3,5,6,8,11,14,29,47,72,89,101]
    idx_to_rank = {ix: r for r, ix in enumerate(slam_idxs)}
    common = sorted(set(all_idxs) & set(slam_idxs))
    print(f"DA帧数={len(all_idxs)}, SLAM帧数={len(slam_idxs)}, 交集帧数={len(common)}")

    scales = {}
    for j, idx in enumerate(common):
        try:
            inv_rel = to_2d(np.load(da_map[idx]))           # 相对逆深度（2D）
            slam_raw = np.load(slam_map[idx])               # 绝对深度（可能是 3D 堆叠）
            depth_abs_2d = extract_slam_depth2d(slam_raw, idx, idx_to_rank, total_slam=len(slam_idxs))
            k = robust_scale_per_frame(depth_abs_2d, inv_rel)
            if k is not None and np.isfinite(k) and k > 0:
                scales[idx] = k
            else:
                print(f"尺度估计失败 idx={idx}: 无有效像素或k无效")
        except Exception as e:
            print(f"尺度估计失败 idx={idx}: {e}")
        if j % PRINT_EVERY == 0:
            print(f"[{j}/{len(common)}] 已估计尺度帧数={len(scales)}")

    if not scales:
        print("未能从交集帧估计到任何尺度，停止。")
        return

    scales_full = interp_scales(scales, all_idxs)
    print(f"尺度范围：min={min(scales_full.values()):.4f}, max={max(scales_full.values()):.4f}")

    for i, idx in enumerate(all_idxs):
        inv_rel = to_2d(np.load(da_map[idx])).astype(np.float32)
        k = float(scales_full[idx])
        depth_new = k / np.maximum(inv_rel, EPS)
        depth_new = np.where(np.isfinite(depth_new) & (depth_new > 0), depth_new, 0.0).astype(np.float32)
        np.save(os.path.join(OUT_DIR, f"{idx:06d}.npy"), depth_new)
        if i % PRINT_EVERY == 0:
            print(f"[{i}/{len(all_idxs)}] 保存 {idx:06d}.npy (k={k:.4f})")

    print("完成：输出到", OUT_DIR)

if __name__ == "__main__":
    main()
