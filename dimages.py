# Copyright (c) 2023 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0
#
# This source code is derived from DROID-SLAM (https://github.com/princeton-vl/DROID-SLAM)
# Copyright (c) 2021, Princeton Vision & Learning Lab, licensed under the BSD 3-Clause License,
# cf. 3rd-party-licenses.txt file in the root directory of this source tree.


import sys
sys.path.append('droid_slam')

from tqdm import tqdm
import numpy as np
import torch
import cv2
import os
import time
import argparse
import time

from droid import Droid
import video_calib











from pathlib import Path

import numpy as np
import cv2
import torch
import os

# def image_stream(imagedir, image_size, calib, stride, num_images, 
#                  camera_model="pinhole"):
#     """ image generator """

#     wd, ht = image_size

#     if len(calib) > 0:
#         calib = np.loadtxt(calib, delimiter=" ")
#     else:
#         example_imfile = sorted(os.listdir(imagedir))[0]
#         image = cv2.imread(os.path.join(imagedir, example_imfile))
#         if image is None:
#             raise ValueError(f"Failed to load example image: {example_imfile}")
#         h0, w0, _ = image.shape
#         calib = np.array([(w0+h0)/2, (w0+h0)/2, w0/2, h0/2, 0, 0, 0, 0, 0])




def image_stream(imagedir, image_size, calib, stride, num_images, camera_model="pinhole"):
    """ image generator """
    import os
    import cv2
    import numpy as np

    wd, ht = image_size

    if len(calib) > 0:
        calib = np.loadtxt(calib, delimiter=" ")
    else:
        # Define valid image extensions
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        # List only files with valid image extensions
        image_files = [f for f in sorted(os.listdir(imagedir)) 
                       if f.lower().endswith(valid_extensions)]
        
        if not image_files:
            raise ValueError(f"No valid image files found in {imagedir}")
        
        example_imfile = image_files[0]
        image = cv2.imread(os.path.join(imagedir, example_imfile))
        if image is None:
            raise ValueError(f"Failed to load example image: {example_imfile}")
        h0, w0, _ = image.shape
        calib = np.array([(w0+h0)/2, (w0+h0)/2, w0/2, h0/2, 0, 0, 0, 0, 0])



    fx, fy, cx, cy = calib[:4]

    # Ensure camera matrix is float32
    K = np.eye(3, dtype=np.float32)
    K[0,0] = fx
    K[0,2] = cx
    K[1,1] = fy
    K[1,2] = cy

    # Ensure distortion coefficients are float32
    dist_coeffs = np.array(calib[4:], dtype=np.float32) if len(calib) > 4 else np.zeros(5, dtype=np.float32)

    image_list = sorted(os.listdir(imagedir))[:num_images:stride]
    image_list = [f for f in image_list if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

    for t, imfile in enumerate(image_list):
        image = cv2.imread(os.path.join(imagedir, imfile))
        if image is None:
            print(f"Warning: Failed to load image {imfile}")
            continue

        # Ensure image is uint8 and RGB
        if image.dtype != np.uint8:
            print(f"Warning: Image {imfile} has dtype {image.dtype}, converting to uint8")
            image = image.astype(np.uint8)

        if len(calib) > 4:
            # Create output image with same shape and dtype
            undistorted_image = np.zeros_like(image, dtype=np.uint8)
            # Debug: Print shapes and types
            # print(f"Image {imfile}: shape={image.shape}, dtype={image.dtype}")
            # print(f"K=\n{K}, dist_coeffs={dist_coeffs}")
            # Perform undistortion with newCameraMatrix=K
            cv2.undistort(image, K, dist_coeffs, undistorted_image, K)
            image = undistorted_image

        h0, w0, _ = image.shape
        h1 = int(h0 * np.sqrt((ht * wd) / (h0 * w0)))
        w1 = int(w0 * np.sqrt((ht * wd) / (h0 * w0)))




        # image = cv2.resize(image, (w1, h1))
        # image = image[:h1-h1%8, :w1-w1%8]
        # image = torch.as_tensor(image).permute(2, 0, 1)





        # 调整图像大小
        image = cv2.resize(image, (w1, h1))
        # 裁剪使尺寸为 8 的倍数
        image = image[:h1-h1%8, :w1-w1%8]
        # 转换为 PyTorch 张量并重排为 [C, H, W]
        image = torch.as_tensor(image).permute(2, 0, 1)

        img_name = f"{t:06d}.png"
        print(img_name)
        output_dir= imagedir.replace("images_","images")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        img_path =f"{output_dir}/{img_name}"
        
        # f"/home/zbf/16t/e/重建3D数据/医学/1new_data/capture-20110222T170751Z1/images/{img_name}"
        # 将 [C, H, W] 转换回 [H, W, C] 并转为 NumPy 数组
        img = image.permute(1, 2, 0).numpy()
        # 确保数据类型为 uint8
        # img = img.astype('uint8') if img.dtype != 'uint8' else img
        # 如果需要 RGB 到 BGR 转换，取消注释以下行
        # img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(img_path, img)











import os
import numpy as np
from pathlib import Path
import cv2

import os
import time
import torch
import threading
import signal
import cv2
import numpy as np
from tqdm import tqdm
from lietorch import SE3
import droid_backends
# from save_reconstruction import save_reconstruction  # 假设 save_reconstruction 在单独文件中
# from visualization import show_image, print_intrinsics, image_stream, video_calib, Droid  # 假设这些函数存在

import open3d as o3d




if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    # parser.add_argument("--imagedir", type=str, default="/home/zbf/16t/e/重建3D数据/医学/o1/image/", help="path to image directory")
    parser.add_argument("--imagedir", type=str, default="/home/zbf/16t/e/重建3D数据/医学/2new_nkj/s5/images_old", help="path to image directory")

    parser.add_argument("--calib", default="", type=str, help="path to calibration file if available")
    parser.add_argument("--opt_intr",default=True, action="store_true", help="activate self-calibration")
    parser.add_argument("--camera_model", default="pinhole", type=str, help="pinhole or mei or focal")
    parser.add_argument("--t0", default=0, type=int, help="starting frame")
    parser.add_argument("--stride", default=1, type=int, help="frame stride")
    parser.add_argument("--num_images", default=None, type=int, help="using only the first n images")
    parser.add_argument("--video_calib", action="store_true", help="create video with intrinsics overlay")
    parser.add_argument("--weights", default="droidcalib.pth")
    parser.add_argument("--buffer", type=int, default=1202)
    # parser.add_argument("--image_size_target", default=[475, 475], help="image width and height; reduce to make inference faster.")
    # parser.add_argument("--image_size_target", default=[512, 512], help="image width and height; reduce to make inference faster.")

    parser.add_argument("--image_size_target", default=[840, 360], help="image width and height; reduce to make inference faster.")

    parser.add_argument("--visualize", default=False, action="store_true")
    parser.add_argument("--beta", type=float, default=0.3, help="weight for translation / rotation components of flow")
    parser.add_argument("--filter_thresh", type=float, default=2.4, help="how much motion before considering new keyframe")
    parser.add_argument("--warmup", type=int, default=8, help="number of warmup frames")
    # parser.add_argument("--keyframe_thresh", type=float, default=4.0, help="threshold to create a new keyframe")
    parser.add_argument("--keyframe_thresh", type=float, default=0.0, help="threshold to create a new keyframe")

    parser.add_argument("--frontend_thresh", type=float, default=16.0, help="add edges between frames whithin this distance")
    parser.add_argument("--frontend_window", type=int, default=25, help="frontend optimization window")
    parser.add_argument("--frontend_radius", type=int, default=2, help="force edges between frames within radius")
    parser.add_argument("--frontend_nms", type=int, default=1, help="non-maximal supression of edges")
    parser.add_argument("--backend_thresh", type=float, default=22.0)
    parser.add_argument("--backend_radius", type=int, default=2)
    parser.add_argument("--backend_nms", type=int, default=3)
    parser.add_argument("--upsample", action="store_true")
    parser.add_argument("--reconstruction_path", default="/home/zbf/16t/e/重建3D数据/医学/2new_nkj/s5/images", help="path to saved reconstruction")
    args = parser.parse_args()

    args.stereo = False
    args.disable_vis = not args.visualize
    torch.multiprocessing.set_start_method('spawn')

    droid = None
    start_time = time.time()

    if args.reconstruction_path is not None:
        args.upsample = True
    # args.upsample = True
    image_stream(args.imagedir, args.image_size_target, args.calib, args.stride, args.num_images, args.camera_model)
      