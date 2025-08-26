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




def print_intrinsics(_intr_est, size_factor, args):
    
    # rescale intrinsics
    intr_est = _intr_est.copy()
    intr_est[0:4:2] /= size_factor[0]
    intr_est[1:4:2] /= size_factor[1]

    # recover initial intrinsics
    example_imfile = sorted(os.listdir(args.imagedir))[0]
    image = cv2.imread(os.path.join(args.imagedir, example_imfile))
    h0, w0, _ = image.shape
    intr_initial = np.array([(w0+h0)/2, (w0+h0)/2, w0/2, h0/2])

    # print self-calibration result
    print("#" * 32)
    print("Initial intrinsics:")
    print("fx = {}, fy = {}, ppx = {}, ppy = {}".format(*intr_initial))

    print("Estimated intrinsics:")

    if args.camera_model == "pinhole" or args.camera_model == "focal":
        print("fx = {:.2f}, fy = {:.2f}, ppx = {:.2f}, ppy = {:.2f}".format(*intr_est))
    else:
        print("fx = {:.2f}, fy = {:.2f}, ppx = {:.2f}, ppy = {:.2f}, xi = {:.3f}".format(*intr_est))


def show_image(image):
    image = image.permute(1, 2, 0).cpu().numpy()
    cv2.imshow('image', image / 255.0)
    cv2.waitKey(1)












import numpy as np
import cv2
import torch
import os

def image_stream(imagedir, image_size, calib, stride, num_images, 
                 camera_model="pinhole"):
    """ image generator """

    wd, ht = image_size

    if len(calib) > 0:
        calib = np.loadtxt(calib, delimiter=" ")
    else:
        example_imfile = sorted(os.listdir(imagedir))[0]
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

        image = cv2.resize(image, (w1, h1))
        image = image[:h1-h1%8, :w1-w1%8]
        image = torch.as_tensor(image).permute(2, 0, 1)

        if camera_model == "pinhole" or camera_model == "focal":
            intrinsics = torch.as_tensor([fx, fy, cx, cy])
        elif camera_model == "mei":
            intrinsics = torch.as_tensor([fx, fy, cx, cy, 0])
        else:
            raise Exception("Camera model not implemented! Choose either \
                             pinhole or mei model.")

        h1, w1 = (image.shape[1], image.shape[2])
        size_factor = [(w1 / w0), (h1 / h0)]
        intrinsics[0::2] *= size_factor[0]
        intrinsics[1::2] *= size_factor[1]

        yield t, image[None], intrinsics, size_factor









def image_stream_(imagedir, image_size, calib, stride, num_images, 
                 camera_model="pinhole"):
    """ image generator """

    wd, ht  = image_size

    if len(calib) > 0:
        calib = np.loadtxt(calib, delimiter=" ")
    else:
        example_imfile = sorted(os.listdir(imagedir))[0]
        image = cv2.imread(os.path.join(imagedir, example_imfile))
        h0, w0, _ = image.shape
        calib = np.array([(w0+h0)/2, (w0+h0)/2, w0/2, h0/2, 0, 0, 0, 0, 0])

    fx, fy, cx, cy = calib[:4]

    K = np.eye(3)
    K[0,0] = fx
    K[0,2] = cx
    K[1,1] = fy
    K[1,2] = cy

    image_list = sorted(os.listdir(imagedir))[:num_images:stride]

    for t, imfile in enumerate(image_list):
        image = cv2.imread(os.path.join(imagedir, imfile))
        if len(calib) > 4:
            image = cv2.undistort(image, K, calib[4:])

        h0, w0, _ = image.shape
        h1 = int(h0 * np.sqrt((ht * wd) / (h0 * w0)))
        w1 = int(w0 * np.sqrt((ht * wd) / (h0 * w0)))

        image = cv2.resize(image, (w1, h1))
        image = image[:h1-h1%8, :w1-w1%8]
        image = torch.as_tensor(image).permute(2, 0, 1)

        if camera_model == "pinhole" or camera_model == "focal":
            intrinsics = torch.as_tensor([fx, fy, cx, cy])
        elif camera_model == "mei":
            intrinsics = torch.as_tensor([fx, fy, cx, cy, 0])
        else:
            raise Exception("Camera model not implemented! Choose either \
                             pinhole or mei model.")

        h1, w1 = (image.shape[1], image.shape[2])
        size_factor = [(w1 / w0), (h1 / h0)]
        intrinsics[0::2] *= size_factor[0]
        intrinsics[1::2] *= size_factor[1]

        yield t, image[None], intrinsics, size_factor


def save_reconstruction_(droid, reconstruction_path):

    from pathlib import Path

    t = droid.video.counter.value
    tstamps = droid.video.tstamp[:t].cpu().numpy()
    images = droid.video.images[:t].cpu().numpy()
    disps = droid.video.disps_up[:t].cpu().numpy()
    poses = droid.video.poses[:t].cpu().numpy()
    intrinsics = droid.video.intrinsics[:t].cpu().numpy()

    Path("reconstructions/{}".format(reconstruction_path)).mkdir(parents=True, exist_ok=True)
    np.save("reconstructions/{}/tstamps.npy".format(reconstruction_path), tstamps)
    np.save("reconstructions/{}/images.npy".format(reconstruction_path), images)
    np.save("reconstructions/{}/disps.npy".format(reconstruction_path), disps)
    np.save("reconstructions/{}/poses.npy".format(reconstruction_path), poses)
    np.save("reconstructions/{}/intrinsics.npy".format(reconstruction_path), intrinsics)





import os
import numpy as np
from pathlib import Path
import cv2

def quaternion_to_rotation_matrix(q):
    """Convert quaternion [qw, qx, qy, qz] to 3x3 rotation matrix."""
    qw, qx, qy, qz = q
    R = np.array([
        [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2]
    ])
    return R

def save_reconstruction(droid, reconstruction_path, camera_model="pinhole"):
    """
    Save DROID-SLAM reconstruction results in COLMAP format.
    
    Args:
        droid: Droid object containing reconstruction data.
        reconstruction_path: Path to save the COLMAP reconstruction.
        camera_model: Camera model used (e.g., "pinhole", "mei").
    """
    # Extract reconstruction data
    t = droid.video.counter.value
    tstamps = droid.video.tstamp[:t].cpu().numpy()
    images = droid.video.images[:t].cpu().numpy()  # Shape: [N, 3, H, W]
    disps = droid.video.disps_up[:t].cpu().numpy()  # Shape: [N, H, W]
    poses = droid.video.poses[:t].cpu().numpy()    # Shape: [N, 7]
    intrinsics = droid.video.intrinsics[:t].cpu().numpy()  # Shape: [N, 4 or 5]

    # Debug: Check shapes
    print(f"Poses shape: {poses.shape}")
    print(f"Poses sample: {poses[:2]}")

    # Create output directory structure for COLMAP
    output_dir = Path(reconstruction_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save cameras.txt
    fx, fy, cx, cy = intrinsics[0][:4]
    if camera_model == "pinhole" or camera_model == "focal":
        camera_model_colmap = "PINHOLE"
        h, w = images.shape[2], images.shape[3]
        camera_params = f"{fx} {fy} {cx} {cy}"
    elif camera_model == "mei":
        camera_model_colmap = "PINHOLE"
        h, w = images.shape[2], images.shape[3]
        camera_params = f"{fx} {fy} {cx} {cy}"
        print("Warning: Mei camera model not fully supported in COLMAP. Using PINHOLE model.")
    else:
        raise ValueError(f"Unsupported camera model: {camera_model}")

    with open(output_dir / "cameras.txt", "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"1 {camera_model_colmap} {w} {h} {camera_params}\n")

    # 2. Save images.txt
    with open(output_dir / "images.txt", "w") as f:
        f.write("# Image list with two lines with data per image:\n")
        f.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        
        for i in range(t):
            # Save image file
            img = images[i].transpose(1, 2, 0)  # Convert from [C, H, W] to [H, W, C]
            img_name = f"{i:06d}.png"
            img_path = images_dir / img_name
            cv2.imwrite(str(img_path), img)

            # Check pose validity
            pose = poses[i]
            if pose.shape != (7,):
                print(f"Warning: Invalid pose at frame {i}, shape: {pose.shape}. Skipping.")
                continue

            # Extract quaternion and translation
            qw, qx, qy, qz, tx, ty, tz = pose

            # Construct 4x4 world-to-camera transformation matrix
            R = quaternion_to_rotation_matrix([qw, qx, qy, qz])
            t = np.array([tx, ty, tz])
            pose_w2c = np.eye(4)
            pose_w2c[:3, :3] = R
            pose_w2c[:3, 3] = t

            # Convert to camera-to-world
            try:
                pose_c2w = np.linalg.inv(pose_w2c)
            except np.linalg.LinAlgError as e:
                print(f"Error: Failed to invert pose at frame {i}: {e}")
                continue

            # Extract rotation and translation for COLMAP
            R_c2w = pose_c2w[:3, :3]
            t_c2w = pose_c2w[:3, 3]

            # Convert rotation matrix to quaternion
            trace = np.trace(R_c2w)
            if trace > 0:
                s = np.sqrt(trace + 1.0) * 2
                qw = 0.25 * s
                qx = (R_c2w[2, 1] - R_c2w[1, 2]) / s
                qy = (R_c2w[0, 2] - R_c2w[2, 0]) / s
                qz = (R_c2w[1, 0] - R_c2w[0, 1]) / s
            else:
                if R_c2w[0, 0] > R_c2w[1, 1] and R_c2w[0, 0] > R_c2w[2, 2]:
                    s = np.sqrt(1.0 + R_c2w[0, 0] - R_c2w[1, 1] - R_c2w[2, 2]) * 2
                    qw = (R_c2w[2, 1] - R_c2w[1, 2]) / s
                    qx = 0.25 * s
                    qy = (R_c2w[0, 1] + R_c2w[1, 0]) / s
                    qz = (R_c2w[0, 2] + R_c2w[2, 0]) / s
                elif R_c2w[1, 1] > R_c2w[2, 2]:
                    s = np.sqrt(1.0 + R_c2w[1, 1] - R_c2w[0, 0] - R_c2w[2, 2]) * 2
                    qw = (R_c2w[0, 2] - R_c2w[2, 0]) / s
                    qx = (R_c2w[0, 1] + R_c2w[1, 0]) / s
                    qy = 0.25 * s
                    qz = (R_c2w[1, 2] + R_c2w[2, 1]) / s
                else:
                    s = np.sqrt(1.0 + R_c2w[2, 2] - R_c2w[0, 0] - R_c2w[1, 1]) * 2
                    qw = (R_c2w[1, 0] - R_c2w[0, 1]) / s
                    qx = (R_c2w[0, 2] + R_c2w[2, 0]) / s
                    qy = (R_c2w[1, 2] + R_c2w[2, 1]) / s
                    qz = 0.25 * s

            # Write to images.txt
            f.write(f"{i+1} {qw} {qx} {qy} {qz} {t_c2w[0]} {t_c2w[1]} {t_c2w[2]} 1 {img_name}\n")
            f.write("\n")  # No 2D-3D correspondences yet

    # 3. Save points3D.txt (empty for now)
    with open(output_dir / "points3D.txt", "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write("")

    # Save original data for debugging
    np.save(output_dir / "tstamps.npy", tstamps)
    np.save(output_dir / "disps.npy", disps)
    np.save(output_dir / "poses.npy", poses)
    np.save(output_dir / "intrinsics.npy", intrinsics)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagedir", type=str,default="/home/zbf/16t/e/重建3D数据/医学/try/images/", help="path to image directory")
    parser.add_argument("--calib", default="", type=str, help="path to calibration file if available")
    parser.add_argument("--opt_intr", action="store_true", help="activate self-calibration")
    parser.add_argument("--camera_model", default="pinhole", type=str, help="pinhole or mei or focal")
    parser.add_argument("--t0", default=0, type=int, help="starting frame")
    parser.add_argument("--stride", default=1, type=int, help="frame stride")
    parser.add_argument("--num_images", default=10, type=int, help="using only the first n images")
    parser.add_argument("--video_calib", action="store_true", help="create video with intrinsics overlay")

    parser.add_argument("--weights", default="droidcalib.pth")
    parser.add_argument("--buffer", type=int, default=1024)
    parser.add_argument("--image_size_target", default=[517, 384], help="image width and height; reduce to make inference faster.")
    parser.add_argument("--visualize", action="store_true")

    parser.add_argument("--beta", type=float, default=0.3, help="weight for translation / rotation components of flow")
    parser.add_argument("--filter_thresh", type=float, default=2.4, help="how much motion before considering new keyframe")
    parser.add_argument("--warmup", type=int, default=8, help="number of warmup frames")
    parser.add_argument("--keyframe_thresh", type=float, default=4.0, help="threshold to create a new keyframe")
    parser.add_argument("--frontend_thresh", type=float, default=16.0, help="add edges between frames whithin this distance")
    parser.add_argument("--frontend_window", type=int, default=25, help="frontend optimization window")
    parser.add_argument("--frontend_radius", type=int, default=2, help="force edges between frames within radius")
    parser.add_argument("--frontend_nms", type=int, default=1, help="non-maximal supression of edges")

    parser.add_argument("--backend_thresh", type=float, default=22.0)
    parser.add_argument("--backend_radius", type=int, default=2)
    parser.add_argument("--backend_nms", type=int, default=3)
    parser.add_argument("--upsample", action="store_true")
    parser.add_argument("--reconstruction_path", default="/home/zbf/Desktop/3DGS_Media/DroidCalib/output", help="path to saved reconstruction")
    args = parser.parse_args()

    args.stereo = False
    args.disable_vis = not args.visualize
    torch.multiprocessing.set_start_method('spawn')

    droid = None
    start_time = time.time()

    # need high resolution depths
    if args.reconstruction_path is not None:
        args.upsample = True

    tstamps = []
    for (t, image, intrinsics, sf) in tqdm(image_stream(args.imagedir, args.image_size_target, 
                                                    args.calib, args.stride, args.num_images, 
                                                    args.camera_model)):
        if t < args.t0:
            continue

        if not args.disable_vis:
            show_image(image[0])

        if droid is None:
            args.image_size = [image.shape[2], image.shape[3]]
            droid = Droid(args)

        droid.track(t, image, intrinsics=intrinsics)

        if args.video_calib:
            intr_t = droid.video.intrinsics[0].clone()
            intr_t[:4] *= 8.0
            intr_t = video_calib.rescale_intr(intr_t, size_factor=sf)
            video_calib.save_image(t, image, intr_t, (time.time() - start_time))

    if args.reconstruction_path is not None:
        save_reconstruction(droid, args.reconstruction_path)

    traj_est, intr_est = droid.terminate(image_stream(args.imagedir, args.image_size_target, 
                                                      args.calib, args.stride, args.num_images))

    print_intrinsics(intr_est, sf, args)

    if args.video_calib:
        intr_t = droid.video.intrinsics[0].clone() 
        intr_t[:4] *= 8.0
        intr_t = video_calib.rescale_intr(intr_t, size_factor=sf)
        video_calib.save_image(9999, image, intr_t, (time.time() - start_time))
        video_calib.create_video()