import sys
sys.path.append('droid_slam')
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"


from tqdm import tqdm
import numpy as np
import torch
import lietorch
import cv2
import os
import glob 
import time
import argparse
import ipdb
from evo.core import lie_algebra as lie
from evo.common_ape_rpe import plot_result
from pathlib import Path
import gc
import time
import torch.nn.functional as F
from droid import Droid
import evo
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface
from evo.core import sync
import evo.main_ape as main_ape
from evo.core.metrics import PoseRelation
from pathlib import Path
import copy
import wandb
from dataclasses import dataclass, field
import dataclasses
from scipy.spatial.transform import Rotation as R

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
from scipy.signal import medfilt
import matplotlib.pyplot as plt
from scipy.linalg import svd


# from slam_ego_action.utils.vis import plot_traj_2


def plot_traj_2(positions, positions_2, title):
    # import ipdb; ipdb.set_trace()

    # try:
    #     positions = traj["positions_xyz"]
    # except KeyError as e:
    #     positions = traj["translation"]


    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Plotting the trajectory
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], label='Trajectory', color='blue', linewidth=0.5)
    ax.plot(positions_2[:, 0], positions_2[:, 1], positions_2[:, 2], label='Trajectory', color='red', linewidth=0.5)
    ax.scatter(positions[0][0], positions[0][1], positions[0][2], color='blue', s=10, label='start')


    # Add axis labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend()
    set_axes_equal(ax)
    plt.show()

    plt.savefig(f"{title}.png")
    plt.close()


def set_axes_equal(ax):
    """Set 3D plot axes to equal scale."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = x_limits[1] - x_limits[0]
    y_range = y_limits[1] - y_limits[0]
    z_range = z_limits[1] - z_limits[0]

    max_range = max(x_range, y_range, z_range)

    x_middle = np.mean(x_limits)
    y_middle = np.mean(y_limits)
    z_middle = np.mean(z_limits)

    ax.set_xlim3d([x_middle - max_range/2, x_middle + max_range/2])
    ax.set_ylim3d([y_middle - max_range/2, y_middle + max_range/2])
    ax.set_zlim3d([z_middle - max_range/2, z_middle + max_range/2])




def show_image(image):
    image = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
    cv2.imshow('image', image / 255.0)
    cv2.waitKey(1)

def precompute_intrinsics(position):
    """Precompute camera intrinsics and undistortion maps."""
    DIM = (1920, 1080)

    if "LeftHand" in position:
        fx, fy, cx, cy = 881.4012585138404, 882.1872367112991, 963.1012584566267, 545.2648056595818
        K = np.array([[fx, 0.0, cx], 
                      [0.0, fy, cy], 
                      [0.0, 0.0, 1.0]])
        D = np.array([[0.06528905596720645], [-0.04392661003747135], 
                      [0.1465041441722569], [-0.11868682185351814]])
    else:
        fx, fy, cx, cy = 887.2669117286963, 886.7391740978426, 956.5648557839978, 541.5371018337319
        K = np.array([[fx, 0.0, cx], 
                      [0.0, fy, cy], 
                      [0.0, 0.0, 1.0]])
        D = np.array([[0.06551194852917967], [-0.10486206704979957], 
                      [0.2461924464041915], [-0.15802057607407685]])

    map1, map2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K, DIM, cv2.CV_16SC2)
    return fx, fy, cx, cy, map1, map2


def setup_plotting(args, index):
    args.plot = True
    args.plot_mode = "xyz"
    args.plot_x_dimension = "seconds"
    args.plot_colormap_min = None
    args.plot_colormap_max = None
    args.plot_colormap_max_percentile = None
    args.map_tile = None
    args.ros_map_yaml = None
    args.serialize_plot = None
    args.save_plot = str(Path(args.traj_path / f"traj{index}-{index+args.frame_overlap}.jpg"))
    args.no_warnings = True
    return args


def filter_low_motion(poses_ref, poses_est, threshold=1e-2):
    """
    Removes timesteps where estimated delta translation is below threshold.

    Args:
        poses_est: (N, 3) estimated trajectory positions
        poses_ref: (N, 3) reference trajectory positions
        threshold: minimum movement required between frames

    Returns:
        filtered_poses_est, filtered_poses_ref
    """

    # Compute delta translation between frames
    delta_est = np.linalg.norm(np.diff(poses_est.positions_xyz, axis=0), axis=1)

    # Create a mask of valid points (i.e., where motion > threshold)
    # Keep both points of the pair (i and i+1) to preserve structure
    keep_mask = np.insert(delta_est > threshold, 0, True)  # Keep first frame by default

    # Apply mask
    # filtered_est = poses_est[keep_mask]
    # filtered_ref = poses_ref[keep_mask]

    # return filtered_est, filtered_ref
    return keep_mask

import numpy as np


def weighted_umeyama(src, dst, weights, estimate_scale=True):
    """
    Weighted Umeyama alignment: estimates Sim(3) (s,R,t) between src and dst using weights.
    
    Args:
        src (np.ndarray): (N, 3) source points
        dst (np.ndarray): (N, 3) destination points
        weights (np.ndarray): (N,) point weights (higher = more important)
        estimate_scale (bool): if True, estimates scale (Sim(3)); else rigid transform (SE(3))

    Returns:
        s (float): scale
        R (3x3 np.ndarray): rotation matrix
        t (3x1 np.ndarray): translation vector
    """
    assert src.shape == dst.shape
    assert src.shape[1] == 3
    # weights = weights / np.sum(weights)  # Normalize weights

    # Compute weighted centroids
    mu_src = np.average(src, axis=0, weights=weights)
    mu_dst = np.average(dst, axis=0, weights=weights)

    # Subtract centroids
    src_centered = src - mu_src
    dst_centered = dst - mu_dst

    # Apply weights
    src_weighted = src_centered * weights[:, np.newaxis]
    
    # Covariance matrix
    Sigma = src_weighted.T @ dst_centered

    # SVD
    U, D, Vt = np.linalg.svd(Sigma)
    R = Vt.T @ U.T

    # Fix reflection if necessary
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    if estimate_scale:
        var_src = np.sum(weights * np.sum(src_centered**2, axis=1))
        s = np.trace(np.diag(D))/var_src
    else:
        s = 1.0

    t = mu_dst - s * R @ mu_src
    return s, R, t

def umeyama_on_rotations(yo):
    # Flatten rotations (assuming Nx3x3 matrices)
    R1 = R_ref.reshape(-1, 3)  # target
    R2 = R_est.reshape(-1, 3)  # to align

    # Compute cross-covariance matrix
    H = R2.T @ R1

    # SVD for optimal rotation
    U, S, Vt = np.linalg.svd(H)
    R_align = Vt.T @ U.T

    # Apply R_align to all estimated rotations
    R_est_aligned = np.einsum('ij,njk->nik', R_align, R_est)


def log_rotation_error(R1, R2):
    # log(R1 @ R2.T) as axis-angle
    R_err = R1 @ R2.T
    rotvec = R.from_matrix(R_err).as_rotvec()
    return rotvec

def sim3_cost(params, src_xyz, dst_xyz, src_rotmats, dst_rotmats, lambda_rot):
    scale = params[0]
    rotvec = params[1:4]
    t = params[4:7]

    R_align = R.from_rotvec(rotvec).as_matrix()

    # Transform source
    src_transformed = scale * (R_align @ src_xyz.T).T + t

    # Translation cost
    trans_error = (src_transformed - dst_xyz).reshape(-1)

    # Rotation cost
    rot_error = []
    for i in range(len(src_rotmats)):
        R_src_i = src_rotmats[i]
        R_dst_i = dst_rotmats[i]
        delta = log_rotation_error(R_dst_i, R_align @ R_src_i)
        rot_error.extend(delta)

    motion_magnitude = np.sum(np.linalg.norm(np.diff(src_xyz, axis=0), axis=1))  # sum of frame-to-frame distances
    motion_magnitude = max(motion_magnitude, 1e-4)
    min_val, max_val = 0.001, 0.1
    lambda_rot_scaled = np.clip(lambda_rot * (1.0 / motion_magnitude), min_val, max_val) 
    

    # Estimate spatial scale of the trajectory (spread of points)
    cloud_scale = np.mean(np.linalg.norm(src_xyz - np.mean(src_xyz, axis=0), axis=1))
    # Use the larger of the true std or a small fraction of the spatial scale
    # trans_norm = max(np.std(trans_error), 0.01 * cloud_scale)
    # trans_norm = max(np.linalg.norm(src_xyz.max(axis=0) - src_xyz.min(axis=0)), 1e-3)
    trans_norm = max(0.01 * cloud_scale,  1e-3)

    # trans_norm = cloud_scale


    # Normalize errors
    # trans_norm = np.std(trans_error) if np.std(trans_error) > 1e-8 else 1.0
    # rot_norm = np.std(rot_error) if np.std(rot_error) > 1e-8 else 1.0
    rot_norm = 1.0

    trans_error_normalized = trans_error / trans_norm
    rot_error = np.asarray(rot_error)
    rot_error_normalized = rot_error / rot_norm
    # rot_error_normalized = rot_error
    print(rot_error_normalized)

    # import ipdb; ipdb.set_trace()
    # Concatenate with weighting
    return np.concatenate([trans_error_normalized, lambda_rot_scaled * rot_error_normalized])
    # return trans_error_normalized


def align_sim3(src_xyz, dst_xyz, src_rotmats, dst_rotmats, lambda_rot=1.0, r_a=None, t_a=None, s=None):
    init_params = np.zeros(7)
    if r_a is None:
        # Initial guess: identity
        init_params[0] = 1.0  # initial scale = 1.0
    else:
        init_params[0] = s
        r_a = R.from_matrix(r_a).as_rotvec()
        init_params[1:4] = r_a
        init_params[4:7] = t_a

    src_xyz = medfilt(src_xyz, kernel_size=(5, 1))
    dst_xyz = medfilt(dst_xyz, kernel_size=(5, 1))
    # import ipdb; ipdb.set_trace()

    result = least_squares(sim3_cost, init_params,
                           args=(src_xyz, dst_xyz, src_rotmats, dst_rotmats, lambda_rot),
                           loss='huber', f_scale=1.0,
                           verbose=2)

    s_opt = result.x[0]
    R_opt = R.from_rotvec(result.x[1:4]).as_matrix()
    t_opt = result.x[4:7]
    return s_opt, R_opt, t_opt


def invert_transform(R, t):
    """Invert a camera-to-world transform."""
    # import ipdb; ipdb.set_trace()
    R_inv = np.transpose(R, (0, 2, 1))
    t_inv = -np.einsum('nij,nj->ni', R_inv, t)
    return R_inv, t_inv

def relative_transform(R_c2_w2, t_w2, R_c1_w1, t_w1):
    """Get transform from camera A frame to camera B frame."""
    # Invert B's pose (world to B)
    R_w2_c2, t_c2 = invert_transform(R_c2_w2, t_w2)
    R_w1_c1, t_c1 = invert_transform(R_c1_w1, t_w1)
    return R_w2_c2, t_c2, R_w1_c1, t_c1
    
    # Compute relative rotation and translation
    # R_delta = np.einsum('nij,nkl->nil', R_wc_ref, R_cw_src)
    # t_diff = t_w_src - t_w_ref
    # t_delta = np.einsum('nij,nj->ni', R_cw_src, t_diff)
    # return R_delta, t_delta



def plot_root_orient(root_orient, smpl_trans, slam_orient, slam_trans=None):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    T = root_orient.shape[0]
    # import ipdb; ipdb.set_trace()
    ax.plot(smpl_trans[:, 0], smpl_trans[:, 1], smpl_trans[:, 2],
            label='SMPL Trajectory', color='black', linewidth=2)

    rot_mats = R.from_matrix(root_orient).as_matrix()

    # Draw 3 local axes per SMPL frame
    for i in range(T):
        origin = smpl_trans[i]
        R_i = rot_mats[i]
        # Local axes
        x_dir, y_dir, z_dir = R_i[:, 0], R_i[:, 1], R_i[:, 2]
        ax.quiver(*origin, *x_dir, color='r', length=0.05, normalize=True)
        ax.quiver(*origin, *y_dir, color='g', length=0.05, normalize=True)
        ax.quiver(*origin, *z_dir, color='b', length=0.05, normalize=True)

    # SLAM trajectory
    if slam_trans is not None:
        ax.plot(slam_trans[:, 0], slam_trans[:, 1], slam_trans[:, 2],
                label='SLAM Trajectory', color='purple', linewidth=2)

    if slam_orient is not None:
        if slam_orient.shape[-1] == 4:
            slam_orient = slam_orient[:, [1, 2, 3, 0]]
            slam_orient = R.from_quat(slam_orient).as_rotvec()
        slam_rot_mats = R.from_matrix(slam_orient).as_matrix()  # (T, 3, 3)
        
        for i in range(T):
            origin = slam_trans[i]
            R_i = slam_rot_mats[i]
            x_dir, y_dir, z_dir = R_i[:, 0], R_i[:, 1], R_i[:, 2]
            ax.quiver(*origin, *x_dir, color='r', length=0.05, normalize=True, alpha=0.5)
            ax.quiver(*origin, *y_dir, color='g', length=0.05, normalize=True, alpha=0.5)
            ax.quiver(*origin, *z_dir, color='b', length=0.05, normalize=True, alpha=0.5)

    ax.set_title("SMPL & SLAM Local Axes per Frame")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()
    plt.show()


def rotation_error_deg(R1, R2):
    """
    Computes angular error in degrees between two rotation matrices.
    R1, R2: (3, 3) numpy arrays or (N, 3, 3) if batched
    Returns: angle in degrees or array of angles
    """
    if R1.ndim == 2:
        R_rel = R1 @ R2.T
        angle = R.from_matrix(R_rel).magnitude() * 180 / np.pi
        return angle
    else:
        R_rel = np.einsum('nij,njk->nik', R1, np.transpose(R2, (0, 2, 1)))
        angles = R.from_matrix(R_rel).magnitude() * 180 / np.pi
        return angles
        

def quaternions_wxyz_to_rotmats(quats_wxyz):
    """
    Converts quaternions in [w, x, y, z] format to (N, 3, 3) rotation matrices.
    
    Args:
        quats_wxyz (np.ndarray): shape (N, 4), quaternions in [w, x, y, z]

    Returns:
        np.ndarray: shape (N, 3, 3), rotation matrices
    """
    # Reorder to [x, y, z, w] for scipy
    for i in range(1, len(quats_wxyz)):
        if np.dot(quats_wxyz[i], quats_wxyz[i - 1]) < 0:
            quats_wxyz[i] = -quats_wxyz[i]
        
    quats_xyzw = quats_wxyz[:, [1, 2, 3, 0]]

    return R.from_quat(quats_xyzw).as_matrix()


def rotmats_to_quats(rotmats):
    """
    Converts quaternions in [w, x, y, z] format to (N, 3, 3) rotation matrices.
    
    Args:
        quats_wxyz (np.ndarray): shape (N, 4), quaternions in [w, x, y, z]

    Returns:
        np.ndarray: shape (N, 3, 3), rotation matrices
    """
    # Reorder to [x, y, z, w] for scipy
    quats_xyzw = R.from_matrix(rotmats).as_quat()

    quats_wxyz = quats_xyzw[:, [3, 0, 1, 2]]

    return quats_wxyz


def estimate_relative_rotation(R_c1_w1, R_c2_w2):
    # Convert to numpy arrays if needed
    R1 = np.asarray(R_c1_w1)  # shape (N, 3, 3)
    R2 = np.asarray(R_c2_w2)  # shape (N, 3, 3)

    # Step 1: For each pair, compute R_rel = R1_i @ R2_i.T
    R2 = np.transpose(R2, (0, 2, 1))
    R_rel = np.einsum('nij,njk->nik', R1, R2)  # R1 @ R2.T

    # Step 2: Average the relative rotations
    R_avg = R_rel.mean(axis=0)

    # Step 3: Project the average back to SO(3) using SVD
    U, _, Vt = svd(R_avg)
    R_c2_to_c1 = U @ Vt

    # Ensure a proper rotation (det = +1)
    if np.linalg.det(R_c2_to_c1) < 0:
        U[:, -1] *= -1
        R_c2_to_c1 = U @ Vt

    return R_c2_to_c1



def perform_umeyama_alignment(args, logger, traj_est, traj_ref, align, align_origin, correct_scale, tstamps_est, tstamps_ref):
    # import ipdb; ipdb.set_trace()

    if tstamps_ref is None:
        tstamps_ref = np.arange(args.batch_size)

    traj_ref = PoseTrajectory3D(
        positions_xyz=traj_ref[:,:3],
        orientations_quat_wxyz=traj_ref[:,3:],
        timestamps=tstamps_ref.astype(np.float64))
    
    traj_est = PoseTrajectory3D(
        positions_xyz=traj_est[:,:3],
        orientations_quat_wxyz=traj_est[:,3:],
        timestamps=tstamps_est.astype(np.float64))


    # import ipdb; ipdb.set_trace()
    traj_ref_synced, traj_est_synced = sync.associate_trajectories(traj_ref, traj_est)

    # mask = filter_low_motion(traj_ref_synced, traj_est_synced)
    # print(mask)
    # # print("________________BEFORE__________________")
    # traj_ref_synced.timestamps = traj_ref_synced.timestamps[mask]
    # traj_ref_synced, traj_est_synced = sync.associate_trajectories(traj_ref, traj_est)

    # # pose_est, pose_ref: Nx3 numpy arrays
    # delta = np.linalg.norm(np.diff(traj_est_synced.positions_xyz, axis=0), axis=1)
    # delta = np.concatenate([[delta[0]], delta])  # pad to size N

    # # Clamp weights
    # min_thresh, max_thresh = 0.01, 0.2
    # weights = np.clip(delta, min_thresh, max_thresh)
    # weights = weights / weights.sum()  # normalize

    # s_a, r, t = weighted_umeyama(traj_ref_synced.positions_xyz, traj_est_synced.positions_xyz, weights)
    # s_a, r, t = weighted_umeyama(traj_est_synced.positions_xyz, raj_ref_synced.positions_xyz, weights)
    traj_est_umeyama = copy.deepcopy(traj_est_synced)

    r_a, t_a, s = traj_est_umeyama.align(traj_ref_synced, correct_scale=True)

    positions_est = traj_est_synced.positions_xyz[args.warmup:]
    positions_ref = traj_ref_synced.positions_xyz[args.warmup:]
    rotations_est = quaternions_wxyz_to_rotmats(traj_est_synced.orientations_quat_wxyz[args.warmup:])
    rotations_ref = quaternions_wxyz_to_rotmats(traj_ref_synced.orientations_quat_wxyz[args.warmup:])

    # positions_est = traj_est_synced.positions_xyz
    # positions_ref = traj_ref_synced.positions_xyz
    # rotations_est = quaternions_wxyz_to_rotmats(traj_est_synced.orientations_quat_wxyz)
    # rotations_ref = quaternions_wxyz_to_rotmats(traj_ref_synced.orientations_quat_wxyz)


    # positions_est = traj_est.positions_xyz
    # positions_ref = traj_ref.positions_xyz
    # rotations_est = quaternions_wxyz_to_rotmats(traj_est.orientations_quat_wxyz)
    # rotations_ref = quaternions_wxyz_to_rotmats(traj_ref.orientations_quat_wxyz)

    # R_w2_c2, t_c2, R_w1_c1, t_c1 = relative_transform(rotations_est, positions_est, rotations_ref, positions_ref)
    # R_c2_to_c1 = estimate_relative_rotation(R_w1_c1, R_w2_c2)

    # R_c2_c1_aligned = np.einsum('ij,njk->nik', R_c2_to_c1, rotations_est)
    # t_w2_aligned = np.einsum('ij,nj->ni', R_c2_to_c1, positions_est)


    # R_c2_c1_aligned = np.einsum('ij,njk->nik', R_c2_to_c1, R_w2_c2)
    # t_w2_aligned = np.einsum('ij,nj->ni', R_c2_to_c1, positions_est)

    

    # rotations_est, positions_est, rotations_ref, positions_ref = relative_transform(rotations_est, positions_est, rotations_ref, positions_ref)

    # traj_ref_inv = PoseTrajectory3D(
    #     positions_xyz=positions_ref,
    #     orientations_quat_wxyz=rotmats_to_quats(rotations_ref),
    #     timestamps=tstamps_ref.astype(np.float64))

    # traj_est_inv = PoseTrajectory3D(
    #     positions_xyz=positions_est,
    #     orientations_quat_wxyz=rotmats_to_quats(rotations_est),
    #     timestamps=tstamps_est.astype(np.float64))

    # traj_ref_inv_synced, traj_est_inv_synced = sync.associate_trajectories(traj_ref_inv, traj_est_inv)
    # traj_est_inv_umeyama = copy.deepcopy(traj_est_inv_synced)

    # r_a, t_a, s = traj_est_inv_umeyama.align(traj_ref_inv_synced, correct_scale=True)

    # positions_est = traj_est_inv_synced.positions_xyz[args.warmup:]
    # positions_ref = traj_ref_inv_synced.positions_xyz[args.warmup:]
    # rotations_est = quaternions_wxyz_to_rotmats(traj_est_inv_synced.orientations_quat_wxyz[args.warmup:])
    # rotations_ref = quaternions_wxyz_to_rotmats(traj_ref_inv_synced.orientations_quat_wxyz[args.warmup:])

    
    

    # R_est_ref, t_est_ref = relative_transform(rotations_est, positions_est, rotations_ref, positions_ref)
    # est_ref = np.einsum('nij,nj->ni', R_est_ref, positions_est)
    # est_ref += t_est_ref
    

    # R_cw_ref = R_cw_ref = rotations_ref.transpose(0,2,1)
    # t_c_ref = -np.einsum('nij,nj->ni', R_cw_ref, positions_est)
    # ipdb> t_c_ref = -np.einsum('nij,nj->ni', R_cw_ref, positions_est)
    # ipdb> R_delta = np.einsum('nij,nkl->nil, R_cw_ref, rotations_est)
    # *** SyntaxError: EOL while scanning string literal
    # ipdb> R_delta = np.einsum('nij,nkl->nil', R_cw_ref, rotations_est)
    # ipdb> t_src_ref_diff = positions_est - positions_ref
    # ipdb> t_delta = np.einsum('nij,nj->ni', R_delta, t_src_ref_diff)
    # ipdb> est_ref = np.einsum('nij,nj->ni', R_delta, positions_est)
    # ipdb> est_ref += t_delta
    # R_c2_w2, t_w2, R_c1_w1, t_w1 = rotations_est, rotations_ref, positions_est, positions_ref

    s, R_opt, t = align_sim3(
        positions_est, positions_ref,
        rotations_est, rotations_ref,
        lambda_rot=0.01, r_a=r_a, t_a=t_a, s=s  # tweak this depending on how much you want to trust rotation vs translation
    )
    # traj_est_aligned = PoseTrajectory3D(
    #     positions_xyz=t_w2_aligned,
    #     orientations_quat_wxyz=rotmats_to_quats(R_c2_c1_aligned),
    #     timestamps=traj_est_synced.timestamps)

    # traj_est_umeyama = copy.deepcopy(traj_est_aligned)
    # r_a, t_a, s = traj_est_umeyama.align(traj_ref_synced, correct_scale=True)

    # s, R_opt, t = align_sim3(
    #     t_w2_aligned, positions_ref,
    #     R_c2_c1_aligned, rotations_ref,
    #     lambda_rot=0.01, r_a=r_a, t_a=t_a, s=s  # tweak this depending on how much you want to trust rotation vs translation
    # )

    # R_w2_c2, R_w1_c1, t_c2, t_c1 = rotations_est, rotations_ref, positions_est, positions_ref
    # R_c2_w2, t_w2, R_c1_w1, t_w1 = relative_transform(R_w2_c2, t_c2, R_w1_c1, t_c1)

    # Step B: Apply Sim(3) to these
    # t_local_c1 = s * (R_opt @ t_c2.T).T + t

    # # # Step C: Move result into **world 1** frame
    # # t_c2_to_w1 = [R_ @ t_ + t_w for R_, t_, t_w in zip(R_c1_w1, t_local_c1, t_w1)]

    # # R_c2_to_w1 = [R_c1 @ R_opt @ R_c2 for R_c1, R_c2 in zip(R_c1_w1, R_w2_c2)]
    # import ipdb; ipdb.set_trace()
    # # R_c2_to_w1 = [R_c1 @ R_opt @ R_c2 for R_c1, R_c2 in zip(R_c1_w1, R_w2_c2)]
    # R_mid = np.einsum("ij,njk->nik", R_opt, R_c2_w2)
    # R_c2_to_w1 = np.einsum("nij,njk->nik", R_c1_w1, R_mid)
    # t_rotated = np.einsum("nij,nj->ni", R_c1_w1, t_local_c1)
    # t_c2_to_w1 = t_rotated + t_w1

    # plot_root_orient(R_w1_c1, t_c1, R_mid, t_local_c1)
    # plot_root_orient(R_c1_w1, t_w1, R_c2_to_w1, t_c2_to_w1)



    src = (s * (R_opt @ positions_est.T)).T + t
    # img_title = str(Path(args.traj_path / f"overlap{index}-{index+args.frame_overlap}"))
    # plot_traj_2(src, positions_ref, img_title)
    # t_w2_aligned
    # src = (s * (R_opt @ t_w2_aligned.T)).T + t
    img_title = str(Path(args.traj_path / f"overlap{index}-{index+args.frame_overlap}"))
    # plot_traj_2(src, positions_ref, img_title)

    # import ipdb; ipdb.set_trace()


    # r_est = np.einsum('ij,njk->nik', R_opt, R_c2_c1_aligned)
    # plot_root_orient(rotations_ref, positions_ref, r_est, src)



    # traj_est__ = copy.deepcopy(traj_est)
    positions_aligned = (s * (R_opt @ traj_est.positions_xyz.T)).T + t

    r_est = np.einsum('ij,njk->nik', R_opt, rotations_est)
    # import ipdb; ipdb.set_trace()
    # plot_root_orient(rotations_ref, positions_ref, rotations_est, positions_est)
    # plot_root_orient(rotations_ref, positions_ref, r_est, src)


    R_est_axes = r_est.transpose(1, 0, 2).reshape(3, -1)
    R_ref_axes = rotations_ref.transpose(1, 0, 2).reshape(3, -1)
    U, _, Vt = np.linalg.svd(R_ref_axes @ R_est_axes.T)
    R_align = U @ Vt
    if np.linalg.det(R_align) < 0:
        U[:, -1] *= -1
        R_align = U @ Vt
    rotations_est_aligned = np.einsum('ij,njk->nik', R_align, r_est)
    # plot_root_orient(rotations_ref, positions_ref, rotations_est_aligned, src)

    R0_ref = rotations_ref[0]
    R0_est = r_est[0]
    R_align_0 = R0_ref @ R0_est.T
    rotations_est_aligned_0 = np.einsum('ij,njk->nik', R_align_0, r_est)
    # plot_root_orient(rotations_ref, positions_ref, rotations_est_aligned_0, src)
    # import ipdb; ipdb.set_trace()
    # R_rel = np.einsum('nij,njk->nik', r_est, np.transpose(rotations_ref, (0, 2, 1)))

    R_rel = np.einsum('nij,njk->nik', rotations_est_aligned, np.transpose(rotations_ref, (0, 2, 1)))
    angles_rad = np.arccos(np.clip((np.trace(R_rel, axis1=1, axis2=2) - 1) / 2.0, -1.0, 1.0))
    print("Mean error (deg):", np.degrees(angles_rad).mean())
    # import ipdb; ipdb.set_trace()

    traj_est_rots = quaternions_wxyz_to_rotmats(traj_est.orientations_quat_wxyz)
    traj_est_rots_aligned = np.einsum('ij,njk->nik', R_opt, traj_est_rots)
    rotations_aligned = np.einsum('ij,njk->nik', R_align, traj_est_rots_aligned)
    
    # Apply the rotation
    # rot_align = R.from_matrix(R_opt)
    # rot_est_aligned = rot_align * rotations_est.as_rotvec()

    # Convert back to [w, x, y, z]
    rotations_aligned = R.from_matrix(rotations_aligned)
    quats_est_aligned_xyzw = rotations_aligned.as_quat()
    quats_est_aligned_wxyz = quats_est_aligned_xyzw[:, [3, 0, 1, 2]]

    traj_est_new = PoseTrajectory3D(
        positions_xyz=positions_aligned,
        orientations_quat_wxyz=quats_est_aligned_wxyz,
        timestamps=traj_est.timestamps)
    # if correct_scale:
    #     traj_est__.scale(s)
    # if align:
    #     traj_est__.transform(lie.se3(r, t))
    # print('traj ref synced positions shape', traj_ref_synced.positions_xyz.shape)
    # print('traj est synced positions shape', traj_est_synced.positions_xyz.shape)
    # import ipdb; ipdb.set_trace()
    # print(traj_ref_synced.timestamps)
    # print(traj_est_synced.timestamps)
    # time.sleep(10)
    # print("________________AFTER_____________________")
    # traj_ref_synced, traj_est_synced = sync.associate_trajectories(traj_ref_synced, traj_est_synced)
    # print(traj_ref_synced.timestamps)
    # print(traj_est_synced.timestamps)



    # r_a, t_a, s = traj_est_synced.align(traj_ref_synced, correct_scale=True)
    # to_ref_origin = traj_est_synced.align_origin(traj_ref_synced)



    result = main_ape.ape(traj_ref_synced, traj_est_synced, est_name='r_a, t_a, s', 
        pose_relation=PoseRelation.translation_part, align=False, correct_scale=False)
    # logger.log({"test/overlap_metrics_table": wandb.Table(columns=["Metric", "Value"], data=[[k, v] for k, v in result.stats.items()])})

    
    args = setup_plotting(args, int(tstamps_ref[0]))

    # if correct_scale:
    #     traj_est.scale(s)
    # if align:
    #     traj_est.transform(lie.se3(r_a, t_a))

    # result = main_ape.ape(traj_ref__, traj_est__, est_name='r_a, t_a, s', 
    #     pose_relation=PoseRelation.translation_part, align=False, correct_scale=False)
    # print(result)
    
    if args:
        # plot_result(args, result, traj_ref, traj_est)
        plot_result(args, result, traj_ref, traj_est_new)
        args.save_plot = Path(args.save_plot)
        save_path = args.save_plot.with_name(f"{args.save_plot.stem}_map{args.save_plot.suffix}")
        logger.log({"overlap_image": wandb.Image(str(save_path)), "step":int(tstamps_ref[0])})
    # if align_origin:
    #     traj_est.transform(to_ref_origin)
    
    # result = main_ape.ape(traj_ref, traj_est, est_name='origin_T', 
    #     pose_relation=PoseRelation.translation_part, align=False, correct_scale=False)
    # print(result)

    # if args:
    #     plot_result(args, result, traj_ref, traj_est)

    traj_est_np = np.concatenate((traj_est_new.positions_xyz, traj_est_new.orientations_quat_wxyz), axis=1)

    return traj_est_np, result


def draw_rotation_frames(R_mats, t_vecs=None, ax=None, length=0.05, skip=10, color='rgb'):

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
    for i in range(0, len(R_mats), skip):
        R = R_mats[i]
        origin = t_vecs[i] if t_vecs is not None else np.zeros(3)
        for j in range(3):  # x, y, z axes
            axis = R[:, j] * length
            ax.quiver(*origin, *axis, color=color[j])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_box_aspect([1, 1, 1])
    return ax

# def relative_transform(R_cw_src, t_w_src, R_cw_ref, t_w_ref):
#     R_wc_ref = R_cw_ref.transpose(0,2,1)
#     t_c_ref = -np.einsum('nij,nj->ni', R_wc_ref, t_w_ref)
#     R_delta = np.einsum('nij,nkl->nil', R_wc_ref, R_cw_src)
#     t_diff = t_w_src - t_w_ref
#     t_delta = np.einsum('nij,nj->ni', R_cw_ref, t_diff)
#     return R_delta, t_delta


def image_stream(datapath, image_size=[320, 512], position="Head", batch_size=None, index=None):
    """ image generator """

    # read all jpg images in folder
    # images_list = sorted(glob.glob(os.path.join(datapath, '*.jpg')))[::args.stride]
    images_list = sorted(glob.glob(os.path.join(datapath, '*.jpg')))
    if batch_size is not None and index is not None:
        if index+batch_size < len(images_list):
            images_list = images_list[index:index+batch_size]
        else:
            images_list = images_list[index:]
        print(f"Operating at index: {index}")
    
    print(len(images_list))
    
    #TODO: check for camera 9/10 and apply calibration according to that
    fx, fy, cx, cy, map1, map2 = precompute_intrinsics(position)

    # assuming all images are the same size
    sample_image = cv2.imread(images_list[0])
    h0, w0, _ = sample_image.shape

    # Compute new size only once
    scaling_factor = np.sqrt((384 * 512) / (h0 * w0))
    h1, w1 = int(h0 * scaling_factor), int(w0 * scaling_factor)

    # Precompute intrinsics tensor (remains constant for all frames)
    intrinsics = torch.as_tensor([fx, fy, cx, cy]).cuda()
    intrinsics[0::2] *= (w1 / w0)  # Adjust cx and fx
    intrinsics[1::2] *= (h1 / h0)  # Adjust cy and fy
    
    for t, imfile in enumerate(images_list):
        image = cv2.imread(imfile)
        # fisheye calibration
        image = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        image = cv2.resize(image, (w1, h1))
        image = image[:h1-h1%8, :w1-w1%8]
        image = torch.from_numpy(image).permute(2,0,1)

        yield t, image[None], intrinsics


def image_stream_pinhole(datapath, image_size=[320, 512], position="Head", batch_size=None, index=None):
    """ image generator """

    # read all jpg images in folder
    # images_list = sorted(glob.glob(os.path.join(datapath, '*.jpg')))[::args.stride]
    images_list = sorted(glob.glob(os.path.join(datapath, '*.jpg')))
    if batch_size is not None and index is not None:
        if index+batch_size < len(images_list):
            images_list = images_list[index:index+batch_size]
        else:
            images_list = images_list[index:]
        print(f"Operating at index: {index}")
    
    print(len(images_list))
    
    #TODO: check for camera 9/10 and apply calibration according to that
    fx, fy, cx, cy, map1, map2 = precompute_intrinsics(position)

    K = np.eye(3)
    K[0,0] = fx
    K[0,2] = cx
    K[1,1] = fy
    K[1,2] = cy
    
    calibs = np.array([-2.744e-01, 1.129e-01, -9.798e-05, 1.821e-04])


    # assuming all images are the same size
    sample_image = cv2.imread(images_list[0])
    h0, w0, _ = sample_image.shape

    # Compute new size only once
    scaling_factor = np.sqrt((384 * 512) / (h0 * w0))
    h1, w1 = int(h0 * scaling_factor), int(w0 * scaling_factor)

    # Precompute intrinsics tensor (remains constant for all frames)
    intrinsics = torch.as_tensor([fx, fy, cx, cy]).cuda()
    intrinsics[0::2] *= (w1 / w0)  # Adjust cx and fx
    intrinsics[1::2] *= (h1 / h0)  # Adjust cy and fy
    
    for t, imfile in enumerate(images_list):
        image = cv2.imread(imfile)
        # fisheye calibration
        # image = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        image = cv2.undistort(image, K, calibs)
        image = cv2.resize(image, (w1, h1))
        image = image[:h1-h1%8, :w1-w1%8]
        image = torch.from_numpy(image).permute(2,0,1)

        yield t, image[None], intrinsics

#TODO: CHECK RECONSTRuction
def save_reconstruction(droid, reconstruction_path):

    from pathlib import Path
    import random
    import string

    t = droid.video.counter.value
    tstamps = droid.video.tstamp[:t].cpu().numpy()
    images = droid.video.images[:t].cpu().numpy()
    disps = droid.video.disps_up[:t].cpu().numpy()
    poses = droid.video.poses[:t].cpu().numpy()
    intrinsics = droid.video.intrinsics[:t].cpu().numpy()

    # Path("reconstructions/{}".format(reconstruction_path)).mkdir(parents=True, exist_ok=True)
    np.save("{}/tstamps.npy".format(reconstruction_path), tstamps)
    np.save("{}/images.npy".format(reconstruction_path), images)
    np.save("{}/disps.npy".format(reconstruction_path), disps)
    np.save("{}/poses.npy".format(reconstruction_path), poses)
    np.save("{}/intrinsics.npy".format(reconstruction_path), intrinsics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath")
    parser.add_argument("--t0", default=5, type=int, help="starting frame")
    parser.add_argument("--calib", type=str, help="path to calibration file")
    parser.add_argument("--ground_truth")
    parser.add_argument("--stride", default=3, type=int, help="frame stride")
    parser.add_argument("--weights", default="droid.pth")
    parser.add_argument("--buffer", type=int, default=1000)
    parser.add_argument("--image_size", default=[328, 584])
    parser.add_argument("--disable_vis", action="store_true")
    parser.add_argument("--batch_size", default=None, type=int)
    parser.add_argument("--frame_overlap", type=int)


    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--filter_thresh", type=float, default=1.75)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--keyframe_thresh", type=float, default=2.25)
    parser.add_argument("--frontend_thresh", type=float, default=12.0)
    parser.add_argument("--frontend_window", type=int, default=25)
    parser.add_argument("--frontend_radius", type=int, default=3)
    parser.add_argument("--frontend_nms", type=int, default=1)

    parser.add_argument("--backend_thresh", type=float, default=15.0)
    parser.add_argument("--backend_radius", type=int, default=3)
    parser.add_argument("--backend_nms", type=int, default=3)
    parser.add_argument("--upsample", action="store_true")
    parser.add_argument("--save_reconstruction", action="store_true")

    args = parser.parse_args()

    args.stereo = False
    args.initialized = False
    torch.multiprocessing.set_start_method('spawn')
    print(f'Running evaluation with args: {args}')
    exp_name = "max_age_25_overlap"
    # exp_name = "batched"

    logger = wandb.init(project="slam_ego_action", name=f"droid-slam-{exp_name}", entity="tanshiv2")
    logger.config.update(args)
    # Initialize table outside the loop
    metrics_table = wandb.Table(columns=["Step", "Metric", "Value"])

    # create paths
    base_dir = os.path.basename(os.path.normpath(args.datapath))
    position = base_dir.split("_")[0]
    # Convert the input path to a Path object
    input_path = Path(args.datapath)

    # Extract the parts you want (e.g., 'subject001/s1/Head_2k/')
    relative_path = input_path.parts[-4:]  # ['subject001', 's1', 'frames', 'Head_2k']
    data_type = input_path.parts[-5]
    output_base = "reconstructions/"
    if args.batch_size:
        args.buffer = args.batch_size
    output_base_dir = Path(output_base, f"experiments_{exp_name}", f"batch_size_{args.batch_size}") if args.batch_size else Path(output_base, 'experiments')


    traj_path = Path(output_base_dir, *relative_path[0:2], relative_path[3])

    # Make sure the output directory and all necessary parent directories exist
    traj_path.mkdir(parents=True, exist_ok=True)

    # import ipdb; ipdb.set_trace()

    args.traj_path = traj_path

    global_traj_est = np.empty((0, 7))

    print("Running evaluation on {}".format(args.datapath))
    if args.batch_size is not None and args.frame_overlap is not None:
        image_files = sorted(glob.glob(os.path.join(args.datapath, "*.jpg")))[args.t0:]
        # image_files = sorted(glob.glob(os.path.join(args.datapath, "*.jpg")))[::args.stride]
        traj_est = np.empty((0,7))
        traj_ref = np.empty((0,7))
        tstamps_ref = None
        # Initialize index
        index = 0
        total_frames = len(image_files)
        batch_num = 0
        while index < total_frames:
            # if index < args.t0:
            #     index += 1
            #     continue
            print(f"batch_num: {batch_num}, index: {index},")
            # if index == 0:
            #     args.initialized = False
            # else:
            #     args.initialized = False
            droid = Droid(args)
            # import ipdb; ipdb.set_trace()
            for (t, image, intrinsics) in tqdm(image_stream(datapath=args.datapath, position=position, batch_size=int(args.batch_size), index=index)):
                if not args.disable_vis:
                    show_image(image)
                droid.track(t, image, intrinsics=intrinsics)

            traj_est = droid.terminate(image_stream(datapath=args.datapath, position=position, batch_size=int(args.batch_size), index=index))
            # condition to check that index is also considering the last batch even if frames < 2000
            tstamps_est = np.arange(index, index + args.batch_size) if index + args.batch_size < total_frames else np.arange(index, total_frames)
            if batch_num > 0:
                # perform_umeyama_alignment(prev_traj_est[-args.frame_overlap:, :], traj_est[:args.frame_overlap, :])
                traj_est_np, result = perform_umeyama_alignment(args, logger, traj_est, traj_ref, align=True, align_origin=False, correct_scale=True,
                                          tstamps_est=tstamps_est, tstamps_ref=tstamps_ref)
                
                for k, v in result.stats.items():
                    print(k,v)
                    metrics_table.add_data(batch_num, k, v)
                
                
                # global_traj_est = np.empty((0, 7))
                traj_ref = traj_est_np
                tstamps_ref = tstamps_est

                # Stack only non-overlapping part
                global_traj_est = np.vstack((global_traj_est, traj_est_np[args.frame_overlap:]))

                index -= args.frame_overlap
            else:
                traj_ref = traj_est
                global_traj_est = np.vstack((global_traj_est, traj_est))
                index -= args.frame_overlap
            # import ipdb; ipdb.set_trace()
            print("BEFORE")
            print(torch.cuda.memory_allocated() / 1024**3, "GB allocated")
            print(torch.cuda.memory_reserved() / 1024**3, "GB reserved")
            droid.cleanup()
            del droid
            print("AFTER")
            print(torch.cuda.memory_allocated() / 1024**3, "GB allocated")
            print(torch.cuda.memory_reserved() / 1024**3, "GB reserved")
            print('shape of trajectory estimation', traj_est.shape)
            index += args.batch_size
            batch_num += 1

        logger.log({"test/overlap_metrics_table": metrics_table})
        
        global_traj_est =  PoseTrajectory3D(
            positions_xyz=global_traj_est[:,:3],
            orientations_quat_wxyz=global_traj_est[:,3:],
            timestamps=np.arange(total_frames).astype(np.float64))

        np.savez(os.path.join(traj_path, f"pred_{position}.npz"), 
            positions_xyz=global_traj_est.positions_xyz, 
            orientations_quat_wxyz=global_traj_est.orientations_quat_wxyz, 
            timestamps=global_traj_est.timestamps)

    elif args.batch_size is not None and args.frame_overlap is None:
        image_files = sorted(glob.glob(os.path.join(args.datapath, "*.jpg")))[args.t0:]
        # image_files = sorted(glob.glob(os.path.join(args.datapath, "*.jpg")))[::args.stride]
        traj_est = np.empty((0,7))
        index = 0
        total_frames = len(image_files)
        batch_num = 2
        while index < total_frames:
            if index < args.t0:
                index += 1
                continue
            print(f"batch_num: {batch_num}, index: {index},")
            # if index == 0:
            #     args.initialized = False
            # else:
            #     args.initialized = False
            droid = Droid(args)
            # import ipdb; ipdb.set_trace()
            for (t, image, intrinsics) in tqdm(image_stream(datapath=args.datapath, position=position, batch_size=int(args.batch_size), index=index)):
                if not args.disable_vis:
                    show_image(image)
                droid.track(t, image, intrinsics=intrinsics)

            global_traj_est = droid.terminate(image_stream(datapath=args.datapath, position=position, batch_size=int(args.batch_size), index=index))
            # condition to check that index is also considering the last batch even if frames < 2000
            tstamps_est = np.arange(index, index + args.batch_size) if index + args.batch_size < total_frames else np.arange(index, total_frames)
            global_traj_est =  PoseTrajectory3D(
            positions_xyz=global_traj_est[:,:3],
            orientations_quat_wxyz=global_traj_est[:,3:],
            timestamps=np.arange(args.batch_size).astype(np.float64))

            np.savez(os.path.join(traj_path, f"batch_{batch_num}.npz"), 
                positions_xyz=global_traj_est.positions_xyz, 
                orientations_quat_wxyz=global_traj_est.orientations_quat_wxyz, 
                timestamps=global_traj_est.timestamps)

            # import ipdb; ipdb.set_trace()
            print("BEFORE")
            print(torch.cuda.memory_allocated() / 1024**3, "GB allocated")
            print(torch.cuda.memory_reserved() / 1024**3, "GB reserved")
            droid.cleanup()
            del droid
            print("AFTER")
            print(torch.cuda.memory_allocated() / 1024**3, "GB allocated")
            print(torch.cuda.memory_reserved() / 1024**3, "GB reserved")
            print('shape of trajectory estimation', traj_est.shape)
            index += args.batch_size
            batch_num += 1
        
            
    else:
        droid = Droid(args)
        time.sleep(5)

        tstamps = []
        for (t, image, intrinsics) in tqdm(image_stream_pinhole(datapath=args.datapath, position=position)):
            if not args.disable_vis:
                show_image(image)
            # ipdb.set_trace()
            if t < args.t0:
                continue
            droid.track(t, image, intrinsics=intrinsics)

        if args.save_reconstruction is not None:
            save_reconstruction(droid, traj_path)

        print('we successfully loaded the images')
        global_traj_est = droid.terminate(image_stream_pinhole(datapath=args.datapath, position=position))
        images_list = sorted(glob.glob(os.path.join(args.datapath, '*.jpg')))
        tstamps_est = [float(x.split('/')[-1][:-4]) for x in images_list]
        global_traj_est =  PoseTrajectory3D(
        positions_xyz=global_traj_est[:,:3],
        orientations_quat_wxyz=global_traj_est[:,3:],
        timestamps=tstamps_est)

        np.savez(os.path.join(traj_path, f"batch_2k.npz"), 
            positions_xyz=global_traj_est.positions_xyz, 
            orientations_quat_wxyz=global_traj_est.orientations_quat_wxyz, 
            timestamps=global_traj_est.timestamps)
        
        import ipdb; ipdb.set_trace()
        
        gt_file = args.ground_truth
        traj_ref = file_interface.read_tum_trajectory_file(gt_file)
        # check for matching timestamps between both trajectories
        traj_ref, global_traj_est = sync.associate_trajectories(traj_ref, global_traj_est)

        # traj_est_aligned = copy.deepcopy(traj_est)
        # traj_est_aligned.align(traj_ref, correct_scale=True)

        result = main_ape.ape(traj_ref, global_traj_est, est_name='traj', pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
        args.plot = True
        args.plot_mode = "xy"
        args.plot_x_dimension = "seconds"
        args.plot_colormap_min = None
        args.plot_colormap_max = None
        args.plot_colormap_max_percentile = None
        args.map_tile = None
        args.ros_map_yaml = None
        args.serialize_plot = None
        args.save_plot = str("res.jpg")

        plot_result(args, result, traj_ref, global_traj_est)
    
        

    
    ### run evaluation ###

    # print("#"*20 + " Results...")

    # # read all jpg images in folder
    # images_list = sorted(glob.glob(os.path.join(args.datapath, '*.jpg')))
    # # images_list = sorted(glob.glob(os.path.join(args.datapath, '*.jpg')))[args.t0::args.stride]
    # tstamps = [float(x.split('/')[-1][:-4]) for x in images_list]

    # traj_est = PoseTrajectory3D(
    #     positions_xyz=traj_est[:,:3],
    #     orientations_quat_wxyz=traj_est[:,3:],
    #     timestamps=np.array(tstamps))

    # np.savez(os.path.join(traj_path, f"pred_{position}.npz"), 
    #     positions_xyz=traj_est.positions_xyz, 
    #     orientations_quat_wxyz=traj_est.orientations_quat_wxyz, 
    #     timestamps=traj_est.timestamps)

    # gt_file = args.ground_truth
    # traj_ref = file_interface.read_tum_trajectory_file(gt_file)
    # # check for matching timestamps between both trajectories
    # traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)

    # # traj_est_aligned = copy.deepcopy(traj_est)
    # # traj_est_aligned.align(traj_ref, correct_scale=True)

    # result = main_ape.ape(traj_ref, traj_est, est_name='traj', 
    #     pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
    
    # args = setup_plotting(args)

    # plot_result(args, result, traj_ref, traj_est)

    # print(result)


