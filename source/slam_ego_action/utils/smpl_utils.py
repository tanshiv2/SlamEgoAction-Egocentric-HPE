import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from typing import List, Tuple
from pathlib import Path
import re
from scipy.signal import medfilt

# from plotting import align_smpl_to_ground
import argparse
from sklearn.linear_model import RANSACRegressor
import torch
import sys
sys.path.append('droid_slam')
import os
import evo
from slam_ego_action.utils.losses import get_objective_function

import numpy as np
import torch
from sklearn.linear_model import RANSACRegressor
from scipy.spatial.transform import Rotation as R
from slam_ego_action.utils.vis import plot_traj, plot_traj_2, plot_traj_2_time, plot_root_orient, plot_lever_arm, plot_rotation_frames_same_origin, plottt, plot_axis_angle_changes, plot_xyz

def align_smpl_to_ground_batched(smpl_trajectories, root_orient_aa=None):
    """
    Args:
        smpl_trajectories: Tensor or np.ndarray of shape (B, T, 3)
        root_orient_aa: Optional, axis-angle rotations, shape (B, T, 3)

    Returns:
        aligned_trajectories: Tensor of shape (B, T, 3)
        offsets: Tensor of shape (B, 3)
    """
    if isinstance(smpl_trajectories, torch.Tensor):
        smpl_trajectories = smpl_trajectories.cpu().numpy()

    B, T, _ = smpl_trajectories.shape
    aligned_trajectories = []
    offsets = []

    for i, b in enumerate(range(B)):
        traj = smpl_trajectories[b]

        og_traj = traj

        # Assume slam_xyz is (T, 3)
        vel = np.diff(traj, axis=0)                 # shape (T-1, 3)
        acc = np.diff(vel, axis=0)                     # shape (T-2, 3)
        # print(acc)

        # Pad to match original length
        vel = np.pad(vel, ((1,0),(0,0)), mode='edge')
        acc = np.pad(acc, ((2,0),(0,0)), mode='edge')

        # Vertical acceleration (assuming Z-up)
        vert_acc = acc[:, 2]
        low_acc = np.abs(vert_acc) < 0.02
        stable_mask = low_acc 
        print(f"sequence {i}: {stable_mask}")
        if np.sum(stable_mask) >= 3:
            traj = traj[stable_mask]
            # pass


        ransac = RANSACRegressor()
        ransac.fit(traj[:, :2], traj[:, 2])
        plane_normal = np.array([ransac.estimator_.coef_[0], ransac.estimator_.coef_[1], -1])
        plane_normal = plane_normal / np.linalg.norm(plane_normal)

        if np.dot(plane_normal, np.array([0, 0, 1])) < 0:
            plane_normal *= -1

        ground_up = np.array([0, 0, 1])
        cos_angle = np.dot(plane_normal, ground_up)
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        axis = np.cross(plane_normal, ground_up)
        axis = axis / np.linalg.norm(axis)

        rotation = R.from_rotvec(axis * angle)
        # aligned_traj = rotation.apply(traj)
        aligned_traj = rotation.apply(og_traj)

        offset = aligned_traj[0, :] - traj[0, :]
        aligned_traj = aligned_traj - offset

        aligned_trajectories.append(aligned_traj)
        offsets.append(offset)

    aligned_trajectories = torch.tensor(aligned_trajectories, dtype=torch.float32)
    offsets = torch.tensor(offsets, dtype=torch.float32)
    return aligned_trajectories, offsets


def align_smpl_to_ground(smpl_trajectory, root_orient_aa=None, smpl_height=None):
    # import ipdb; ipdb.set_trace()
    # mask = get_standing_poses(smpl_trajectory, smpl_height)
    # print(smpl_trajectory)

    
    # inliers = ransac.inlier_mask_

    # # 2) Recompute plane normal with inliers
    # a, b = np.polyfit(
    #     smpl_trajectory[inliers, 0],
    #     smpl_trajectory[inliers, 2],
    #     1
    # )
    # normal = np.array([a, b, -1.0])
    # normal /= np.linalg.norm(normal)
    # if normal[2] < 0: normal *= -1

    # og_traj = smpl_trajectory

    # # Assume slam_xyz is (T, 3)
    # vel = np.diff(smpl_trajectory, axis=0)                 # shape (T-1, 3)
    # acc = np.diff(vel, axis=0)                     # shape (T-2, 3)
    # # print(acc)

    # # Pad to match original length
    # vel = np.pad(vel, ((1,0),(0,0)), mode='edge')
    # acc = np.pad(acc, ((2,0),(0,0)), mode='edge')

    # # Vertical acceleration (assuming Z-up)
    # vert_acc = acc[:, 2]
    # low_acc = np.abs(vert_acc) < 0.02
    # stable_mask = low_acc 
    # # print(f"sequence {i}: {stable_mask}")
    # if np.sum(stable_mask) >= 3:
    #     smpl_trajectory = smpl_trajectory[stable_mask]
    
    # print(stable_mask.sum())

    # Fit a plane to the data using RANSAC
    smpl_trajectory = medfilt(smpl_trajectory, kernel_size=(3, 1))  # filter only in time, not across xyz

    ransac = RANSACRegressor()
    # ransac.fit(og_traj[:, :2], og_traj[:, 2])  # Fit plane in XY coordinates (z = f(x, y))
    ransac.fit(smpl_trajectory[:, :2], smpl_trajectory[:, 2])  # Fit plane in XY coordinates (z = f(x, y))

    # Get the estimated plane normal (this is what we're interested in)
    plane_normal = np.array([ransac.estimator_.coef_[0], ransac.estimator_.coef_[1], -1])

    # Normalize the normal vector
    plane_normal = plane_normal / np.linalg.norm(plane_normal)

    if np.dot(plane_normal, np.array([0, 0, 1])) < 0:
        # print("yes it was flipped")
        plane_normal *= -1

    # Ground up direction (assumed to be pointing upwards along Z-axis)
    ground_up = np.array([0, 0, 1])


    # Compute the angle between the plane normal and the ground's "up" direction
    # cos_angle = np.dot(plane_normal, ground_up)  # Dot product
    # plane_normal = normal
    cos_angle = np.dot(plane_normal, ground_up)  # Dot product
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))  # Clip to avoid numerical issues

    # Compute the axis of rotation (cross product of the two vectors)
    axis = np.cross(plane_normal, ground_up)
    axis = axis / np.linalg.norm(axis)  # Normalize the axis

    # Create a rotation matrix for the computed axis and angle
    rotation = R.from_rotvec(axis * angle)
    # import ipdb; ipdb.set_trace()
    # rotation = R.from_euler('y', angle)
    # rotation_2 = R.from_euler('x', angle)

    # Apply the rotation to the entire trajectory
    aligned_smpl_trajectory = rotation.apply(smpl_trajectory)
    # aligned_smpl_trajectory, dir_rotation = align_direction_to_x_axis(aligned_smpl_trajectory)


    # root_orient_aa = np.array([0, 0, 0]) if root_orient_aa is None else rotation.apply(root_orient_aa)


    if root_orient_aa is not None:
        print(root_orient_aa)
        # Convert root_orient_aa (axis-angle rotations) to Rotation objects
        # root_rot = R.from_rotvec(root_orient_aa)

        # Apply the ground alignment rotation to each root orientation
        # root_orient_aa = rotation * root_orient_aa # This applies the rotation to each of the 663 rotations
        if root_orient_aa.shape[-1] == 3:
            root_orient_aa = R.from_rotvec(root_orient_aa)
            root_orient_aa = rotation * root_orient_aa
            root_orient_aa = R.as_rotvec(root_orient_aa)
        else:
            rotation = rotation.as_matrix()
            root_orient_aa = root_orient_aa[:, [1, 2, 3, 0]]
            root_orient_aa = R.from_quat(root_orient_aa).inv().as_matrix()
            root_orient_aa = np.einsum('ij,njk->nik', rotation, root_orient_aa)
            root_orient_aa = R.from_matrix(root_orient_aa).as_rotvec()
            # root_orient_aa = R.as_rotvec(root_orient_aa)
            
        # pass

        # Convert the rotated root orientations back to axis-angle representation
        # root_orient_aa = rotated_root.as_rotvec()

    offset = torch.Tensor(aligned_smpl_trajectory[0, :]) - smpl_trajectory[0, :]
    aligned_smpl_trajectory = torch.Tensor(aligned_smpl_trajectory) - offset
    #TODO: plot rotation orientation
    
    return aligned_smpl_trajectory, root_orient_aa


def get_standing_poses(traj, height, height_thresh=0.1):
    """
    Returns a boolean mask where the pelvis is at average height.
    """
    # velocity = np.linalg.norm(np.diff(pelvis_traj, axis=0, prepend=pelvis_traj[:1]), axis=1)
    height = traj[:, 2]
    mean_height = np.mean(height)
    return (velocity < vel_thresh) & (np.abs(height - mean_height) < height_thresh)



def markley_weighted_average(rotations, weights):
    quats = np.array([r.as_quat() for r in rotations])  # shape: (N, 4)

    # Weighted outer product of quaternions
    A = np.zeros((4, 4))
    for q, w in zip(quats, weights):
        A += w * np.outer(q, q)

    # Eigenvector of largest eigenvalue gives average quaternion
    eigvals, eigvecs = np.linalg.eigh(A)
    avg_quat = eigvecs[:, np.argmax(eigvals)]
    global_rot = R.from_quat(avg_quat)
    return global_rot


def segment_trajectory(traj: np.ndarray, segment_size: int, overlap: int = 0) -> List[np.ndarray]:
    step = segment_size - overlap
    return [traj[i:i + segment_size] for i in range(0, len(traj) - segment_size + 1, step)]


def transform_traj(traj: np.ndarray, scale: float, rotvec: np.ndarray, trans) -> np.ndarray:
    return scale * R.from_rotvec(rotvec).apply(traj)


def smpl_global_orient(rotation):
    slam_rot_mats = R.from_rotvec(rotation).as_matrix()  # (T, 3, 3)

    # Assume SMPL faces along +Z axis in its local frame
    smpl_facing_dirs = slam_rot_mats @ np.array([0, 0, 1])  # (T, 3)

    return smpl_facing_dirs


def compute_direction_vectors(positions):
    """
    Compute direction of travel vectors from a list of translation positions.
    
    Args:
        positions (np.ndarray): Nx2 or Nx3 array of positions (2D or 3D)
        
    Returns:
        directions (np.ndarray): (N-1)x2 or (N-1)x3 unit vectors of motion direction
    """
    deltas = np.diff(positions, axis=0)
    norms = np.linalg.norm(deltas, axis=1, keepdims=True)
    
    # Avoid division by zero
    norms[norms == 0] = 1.0
    
    directions = deltas / norms
    return directions
    

def slam_to_smpl_og(slam_traj, slam_rot, smpl_traj, smpl_rot, R_offset, t_offset, num):

    num = str(num)

    # Rotation from SLAM to SMPL
    # plot_traj(slam_traj, f"before{num}")
    # smpl_rot[0] = [1, 1, 1]

    if slam_rot.shape[-1] == 4:
        slam_rot = slam_rot[:, [1,2,3,0]]
        slam_rot = R.from_quat(slam_rot).as_rotvec()

    # Convert to rotation matrices
    R_O0_ = R.from_rotvec(smpl_rot[0]).as_matrix()  # (3, 3)
    R_V0_ = R.from_rotvec(slam_rot[0]).as_matrix()  # (3, 3)
    R_delta_init = R_O0_ @ R_V0_.T

    # Translation from SLAM to SMPL
    t_delta_init = smpl_traj[0] - R_delta_init @ slam_traj[0]

    # import ipdb; ipdb.set_trace()

    aligned_rotations = R_delta_init @ R_V0_
    aligned_translations = (R_delta_init @ slam_traj.T).T + t_delta_init

    # plot_traj(aligned_translations, f"aligned{num}")


    vertex_poses = smpl_rot.shape[0]
    
    q_o0_rotvec = smpl_rot[0]
    q_v0_rotvec = slam_rot[0]
    # 1) At frame 0, gather your known poses:
    R_O0 = R.from_rotvec(q_o0_rotvec).as_matrix()   # or however you have it
    t_O0 = smpl_traj[0]  # shape (3,)
    R_V0 = R.from_rotvec(q_v0_rotvec).as_matrix()
    # import ipdb; ipdb.set_trace()

    # plot_lever_arm(smpl_traj[0], t_offset)

    # t_V0 = R_O0 @ t_offset + t_O0
    # # plot_lever_arm(smpl_traj[0], t_V0)

    # offsets = t_V0 - slam_traj[0]
    # slam_traj += offsets

    # 2) Compute the constant offset H_Δ and its inverse:
    # R_delta   = R_O0.T @ R_V0
    # t_delta   = R_O0.T @ (t_V0 - t_O0)

    # Inverse offset:
    # R_delta_inv = R_delta.T
    # t_delta_inv = - R_delta_inv @ t_delta

    rotations, translations = np.zeros((vertex_poses, 3)), np.zeros((vertex_poses, 3))

    

    # R_align = np.array([
    #         [0, 0, -1],
    #         [0, 1, 0],
    #         [1, 0, 0]
    #     ])  # shape (3, 3) 
    
    # t_offset = t_offset[[2, 1, 0]]
    
    # slam_rot = np.einsum('ij,njk,kl->nil', R_align, R.from_rotvec(slam_rot).as_matrix(), R_align.T)
    # # slam_rot = R_align @ R.from_rotvec(slam_rot).as_matrix()
    # slam_rot = R.from_matrix(slam_rot).as_rotvec()


    # Example usage:
    # for i in range(vertex_poses):
    #     R_Vi = R.from_rotvec(slam_rot[i]).as_matrix()
    #     t_Vi = slam_traj[i]
    #     ## what is the purpose of R_delta_inv
    #     R_Oi, t_Oi = recover_pelvis_pose(R_Vi, t_Vi, R_delta_inv, t_delta_inv)
    #     # Now R_Oi, t_Oi are your pelvis rotation & translation at frame i
    #     rotations[i] = R.from_matrix(R_Oi).as_rotvec()
    #     translations[i] = t_Oi



    slam_rot = R_offset * R.from_rotvec(slam_rot)
    slam_rot = slam_rot.as_rotvec()
    # R_offset = R_offset.as_matrix()

    for i in range(vertex_poses):
        # SLAM frame's orientation and translation at time i
        R_Vi = R.from_rotvec(slam_rot[i]).as_matrix()
        t_Vi = slam_traj[i]

        # At frame 0, establish the "virtual sensor" offset
        if i == 0:
            R_O0 = R.from_rotvec(smpl_rot[0]).as_matrix()
            R_V0 = R.from_rotvec(slam_rot[0]).as_matrix()
            t_O0 = smpl_traj[0]
            t_V0 = R_O0 @ t_offset + t_O0

            offset = t_V0 - t_Vi
            slam_traj += offset  # align SLAM to virtual sensor
            t_Vi = slam_traj[i]

            R_delta   = R_O0.T @ R_V0
            R_delta_inv = R_delta.T

            # # Convert SMPL rotations to matrices (shape: T x 3 x 3)

            # # Get SLAM forward vector from first two frames, flatten Y
            # slam_forward = slam_traj[1] - slam_traj[0]
            # slam_forward[2] = 0
            # slam_forward /= np.linalg.norm(slam_forward)

            # # Get SMPL forward at frame 0, flatten Y
            # smpl_forward_0 = R_O0 @ np.array([0, 0, 1])
            # smpl_forward_0[1] = 0
            # smpl_forward_0 /= np.linalg.norm(smpl_forward_0)

            # # Rotation from SMPL forward to SLAM forward
            # axis = np.cross(smpl_forward_0, slam_forward)
            # angle = np.arccos(np.clip(np.dot(smpl_forward_0, slam_forward), -1.0, 1.0))
            # if np.linalg.norm(axis) > 1e-6:
            #     axis = axis / np.linalg.norm(axis)
            #     delta_rot_mat = R.from_rotvec(axis * angle).as_matrix()
            # else:
            #     delta_rot_mat = np.eye(3)

            # # Apply alignment to frame 0 root rotation
            # R_smpl_aligned = np.empty_like(R.from_rotvec(slam_rot).as_matrix())
            # R_smpl_aligned[0] = delta_rot_mat @ RO0

            # # Apply relative rotations to subsequent frames
            # for i in range(1, len(R_smpl)):
            #     delta = R_smpl[i - 1].T @ R_smpl[i]
            #     R_smpl_aligned[i] = R_smpl_aligned[i - 1] @ delta

            # # Convert back to rotvecs for later use
            # smpl_rot_aligned = R.from_matrix(R_smpl_aligned).as_rotvec()

        # For every frame, infer pelvis from sensor pose
        # This is the *direct* transform: invert local lever arm transform
        # R_Vi_fixed = R_offset @ R_Vi @ R_delta_inv
        R_Vi_fixed = R_Vi @ R_delta_inv
        t_Oi = t_Vi - R_Vi_fixed @ t_offset
        R_Oi = R_Vi_fixed # Assume sensor and pelvis aligned in rotation
        # Original SMPL rotation for this frame
        # R_Oi_smpl = R.from_rotvec(smpl_rot[i]).as_matrix()

        # # Extract the Y axis from SLAM, and X/Z from SMPL
        # x_smpl = R_Oi_smpl[:, 0]
        # y_smpl = R_Oi_smpl[:, 1]
        # z_slam = R_Vi_fixed[:, 2]
        # z_slam /= np.linalg.norm(z_slam)

        # # Recompute X and Y to preserve orientation as much as possible
        # # First, recompute Y to be orthogonal to both Z and SMPL's X
        # y_new = np.cross(z_slam, x_smpl)
        # y_new /= np.linalg.norm(y_new)

        # # Then recompute X to ensure right-handedness
        # x_new = np.cross(y_new, z_slam)
        # x_new /= np.linalg.norm(x_new)

        # # Form rotation matrix
        # R_Oi = np.stack([x_new, y_new, z_slam], axis=1)

        rotations[i] = R.from_matrix(R_Oi).as_rotvec()
        translations[i] = t_Oi

        # Typically Z+ is SMPL forward direction in local space
        # smpl_local_forward = np.array([0, 1, 0])
        # smpl_forward_world = R.from_rotvec(smpl_rot[i]).as_matrix() @ smpl_local_forward  # (T, 3)

        # # import ipdb; ipdb.set_trace()
        # smpl_rot__ = R.from_rotvec(smpl_rot[i]).as_euler('XYZ')  # (3,) Euler
        # slam_rot__ = R.from_matrix(R_Oi).as_euler('XYZ')  # or from_rotvec if in that form
        # rotations[i] = smpl_rot__.copy()
        # rotations[i][1] = slam_rot__[1]
        # rotations[i] = R.from_euler('XYZ', rotations[i]).as_rotvec()


        # if i == 49:
        #     plot_rotation_frames_same_origin(R_Vi, R_Oi, R_delta_inv)

    # plottt(rotations, smpl_rot)
    
    # if num == "13":
        # plot_traj_2_time(slam_traj, translations, "Pelvis to root alignment")
        # plot_root_orient(slam_rot, slam_traj, rotations, translations)
        # plottt(R.from_rotvec(rotations).as_matrix(), R.from_rotvec(smpl_rot).as_matrix())

        # mappings = plottt(R.from_rotvec(slam_rot).as_matrix(), R.from_rotvec(smpl_rot).as_matrix())
        # print(mappings)

        # # Print for first frame
        # print("Frame 0 mapping:")
        # print("Frame 0 axis mapping:")
        # for from_axis, result in mappings[0].items():
        #     print(f"R_O {from_axis} → R_V {result['mapped_to']} ({'flipped' if result['flip'] else 'same'})  dot={result['dot']:.2f}")
        

        # plot_axis_angle_changes(R.from_rotvec(slam_rot).as_matrix(), R.from_rotvec(smpl_rot).as_matrix())


    
    # plot_traj(translations, f"result{num}")
    # if num == "124":
    #     plot_xyz(smpl_rot)
    #     plot_traj_2(slam_traj, translations, "haha")
        # plot_root_orient(smpl_rot, smpl_traj, slam_rot, translations)
        # plot_root_orient(slam_rot, slam_traj, slam_rot, translations)
        # plottt(R.from_rotvec(rotations).as_matrix(), R.from_rotvec(smpl_rot).as_matrix())

        # mappings = plottt(R.from_rotvec(slam_rot).as_matrix(), R.from_rotvec(smpl_rot).as_matrix())

        # # Print for first frame
        # # print("Frame 0 mapping:")
        # # for orig_axis, (new_axis, flip_status) in mappings[0].items():
        # #     print(f"  R_O {orig_axis} → R_V {new_axis} ({flip_status})")
        # print("Frame 0 axis mapping:")
        # for from_axis, result in mappings[0].items():
        #     print(f"R_O {from_axis} → R_V {result['mapped_to']} ({'flipped' if result['flip'] else 'same'})  dot={result['dot']:.2f}")

        # plot_axis_angle_changes(R.from_rotvec(slam_rot).as_matrix(), R.from_rotvec(smpl_rot).as_matrix())


    
    return rotations, translations


# from scipy.spatial.transform import Rotation as R
# import numpy as np

# def slam_to_smpl(slam_traj, slam_rot, smpl_traj, smpl_rot, R_offset, t_offset, num):
#     """
#     Align SLAM trajectory/orientations to SMPL pelvis frame using relative pose accumulation.
#     Steps:
#     1. Apply known sensor-to-pelvis (lever-arm) offset
#     2. Compute initial frame alignment (rotation + translation)
#     3. Propagate pelvis pose using SLAM relative motion, corrected by lever-arm transform
#     Returns:
#         rotations (T, 3) - aligned pelvis orientations in axis-angle
#         translations (T, 3) - aligned pelvis positions
#     """

#     T = len(slam_traj)

#     # Convert SLAM rotation to axis-angle if needed
#     if slam_rot.shape[-1] == 4:
#         slam_rot = slam_rot[:, [1, 2, 3, 0]]  # [x y z w] → [w x y z]
#         slam_rot = R.from_quat(slam_rot).as_rotvec()

#     # Apply fixed offset rotation (sensor to body)
#     # slam_rot = (R_offset * R.from_rotvec(slam_rot)).as_rotvec()

#     aligned_rot = np.zeros((T, 3))
#     aligned_traj = np.zeros((T, 3))

#     # Frame 0: initial alignment
#     R_V0 = R.from_rotvec(slam_rot[0]).as_matrix()
#     t_V0 = slam_traj[0]
#     R_O0 = R.from_rotvec(smpl_rot[0]).as_matrix()
#     t_O0 = smpl_traj[0]

#     # Initial virtual pelvis pose
#     t_virtual_pelvis_0 = t_V0 + R_V0 @ (-t_offset)
#     R_delta = R_O0 @ R_V0.T

#     aligned_rot[0] = R.from_matrix(R_O0).as_rotvec()
#     aligned_traj[0] = t_O0

#     # Propagate forward using delta poses
#     for i in range(1, T):
#         # Relative camera motion
#         R_prev = R.from_rotvec(slam_rot[i - 1]).as_matrix()
#         R_curr = R.from_rotvec(slam_rot[i]).as_matrix()
#         t_prev = slam_traj[i - 1]
#         t_curr = slam_traj[i]

#         # Camera SE(3) motion
#         R_rel = R_prev.T @ R_curr
#         t_rel = R_prev.T @ (t_curr - t_prev)

#         # Build T_delta at t-1 and t (inverse camera-to-pelvis)
#         T_delta_prev = np.eye(4)
#         T_delta_prev[:3, :3] = R_prev @ R_offset.as_matrix()
#         T_delta_prev[:3, 3] = R_prev @ R_offset.as_matrix() @ (-t_offset)

#         T_delta_curr = np.eye(4)
#         T_delta_curr[:3, :3] = R_curr @ R_offset.as_matrix()
#         T_delta_curr[:3, 3] = R_curr @ R_offset.as_matrix() @ (-t_offset)

#         # Relative transform in pelvis frame
#         Delta_T = np.eye(4)
#         Delta_T[:3, :3] = R_rel
#         Delta_T[:3, 3] = t_rel

#         Delta_pelvis = T_delta_prev @ Delta_T @ np.linalg.inv(T_delta_curr)

#         # Update pelvis pose
#         T_prev = np.eye(4)
#         T_prev[:3, :3] = R.from_rotvec(aligned_rot[i - 1]).as_matrix()
#         T_prev[:3, 3] = aligned_traj[i - 1]

#         T_curr = T_prev @ Delta_pelvis

#         aligned_rot[i] = R.from_matrix(T_curr[:3, :3]).as_rotvec()
#         aligned_traj[i] = T_curr[:3, 3]

#     if num == "07":
#         plot_traj_2(smpl_traj, aligned_traj, "haha")

#     return aligned_rot, aligned_traj


def slam_to_smpl(slam_traj, slam_rot, smpl_traj, smpl_rot, R_offset, t_offset, num):
    """
    Align SLAM trajectory/orientations to SMPL pelvis frame.
    Steps:
    1. Apply known sensor-to-pelvis (lever-arm) offset
    2. Compute per-sequence rotation correction to align first frame
    3. Apply correction to full sequence
    Returns:
        rotations (T, 3) - aligned pelvis orientations in axis-angle
        translations (T, 3) - aligned pelvis positions
    """

    T = len(slam_traj)

    # Convert SLAM rotation to axis-angle if needed
    if slam_rot.shape[-1] == 4:
        slam_rot = slam_rot[:, [1, 2, 3, 0]]  # [x y z w] → [w x y z]
        slam_rot = R.from_quat(slam_rot).as_rotvec()

    # Apply R_offset to SLAM orientations
    slam_rot = (R_offset * R.from_rotvec(slam_rot)).as_rotvec()

    # Initialize output
    aligned_rot = np.zeros((T, 3))
    aligned_traj = np.zeros((T, 3))

    # Step 1: Compute virtual pelvis pose at frame 0 from SLAM
    R_V0 = R.from_rotvec(slam_rot[0]).as_matrix()
    t_V0 = slam_traj[0]
    R_O0 = R.from_rotvec(smpl_rot[0]).as_matrix()
    t_O0 = smpl_traj[0]

    # Sensor is offset from pelvis by t_offset (in pelvis frame)
    # So pelvis is located at:
    t_virtual_pelvis_0 = t_V0 + R_V0 @ (-t_offset)  # inverse lever arm
    # Or equivalently: sensor → pelvis: x_pelvis = R_V @ (-t_offset) + t_sensor

    R_delta = R_O0 @ R_V0.T

    for i in range(T):
        R_Vi = R.from_rotvec(slam_rot[i]).as_matrix()
        t_Vi = slam_traj[i]

        # Apply lever arm translation offset
        t_Oi = t_Vi + R_Vi @ (-t_offset)
        aligned_traj[i] = t_Oi

        # Apply rotation correction
        R_new = R_delta @ R_Vi
        # aligned_rot[i] = R.from_matrix(R_new).as_rotvec()

        smpl_rot__ = R.from_rotvec(smpl_rot[i]).as_euler('XYZ')  # (3,) Euler
        slam_rot__ = R.from_matrix(R_new).as_euler('XYZ')  # or from_rotvec if in that form
        aligned_rot[i] = smpl_rot__.copy()
        aligned_rot[i][1] = slam_rot__[1]
        aligned_rot[i] = R.from_euler('XYZ', aligned_rot[i]).as_rotvec()
    aligned_traj += smpl_traj[0] - aligned_traj[0]

    # uncomment to plot final segment trajectory
    # if num == "13":
    #     slam_traj += smpl_traj[0] - slam_traj[0]
    #     plot_traj_2(slam_traj, aligned_traj, "Pelvis to root alignment")


    # # Apply R_delta to all orientations and positions
    # for i in range(T):
    #     # rotate orientation
    #     R_orig = R.from_rotvec(aligned_rot[i]).as_matrix()
    #     R_new = R_delta @ R_orig
    #     aligned_rot[i] = R.from_matrix(R_new).as_rotvec()

    #     # rotate position
    #     aligned_traj[i] = R_delta @ (aligned_traj[i] - aligned_traj[0]) + smpl_traj[0]



    return aligned_rot, aligned_traj




# def slam_to_smpl(slam_traj, slam_rot, smpl_traj, smpl_rot, R_offset, t_offset, num):
#     """
#     Align SLAM trajectory/orientations to SMPL pelvis frame.
#     Steps:
#     1. Apply known sensor-to-pelvis (lever-arm) offset
#     2. Compute per-sequence rotation correction to align first frame
#     3. Apply correction to full sequence
#     Returns:
#         rotations (T, 3) - aligned pelvis orientations in axis-angle
#         translations (T, 3) - aligned pelvis positions
#     """

#     T = len(slam_traj)

#     # Convert SLAM rotation to axis-angle if needed
#     if slam_rot.shape[-1] == 4:
#         slam_rot = slam_rot[:, [1, 2, 3, 0]]  # [x y z w] → [w x y z]
#         slam_rot = R.from_quat(slam_rot).as_rotvec()

#     # Apply R_offset to SLAM orientation
#     R_offset = R_offset.as_matrix()
#     # slam_rot = (R_offset * R.from_rotvec(slam_rot)).as_rotvec()

#     # Initialize output
#     aligned_rot = np.zeros((T, 3))
#     aligned_traj = np.zeros((T, 3))

#     # Step 1: Compute virtual pelvis pose at frame 0 from SLAM
#     R_V0 = R.from_rotvec(slam_rot[0]).as_matrix()
#     t_V0 = slam_traj[0]
#     R_O0 = R.from_rotvec(smpl_rot[0]).as_matrix()
#     t_O0 = smpl_traj[0]

#     # Sensor is offset from pelvis by t_offset (in pelvis frame)
#     # So pelvis is located at:
#     t_virtual_pelvis_0 = t_V0 + R_V0 @ (-t_offset)  # inverse lever arm
#     # Or equivalently: sensor → pelvis: x_pelvis = R_V @ (-t_offset) + t_sensor

#     R_delta = R_O0 @ R_V0.T

#     for i in range(T):
#         if i == 0:
#             R_Vi = R_offset @ R.from_rotvec(slam_rot[i]).as_matrix()
#         else:
#             R_Vi =  R_offset @ R.from_rotvec(slam_rot[i]).as_matrix() @ slam_prev.T
#         slam_prev = R_Vi
#         t_Vi = slam_traj[i]

#         # Apply lever arm translation offset
#         if i == 0:
#            t_Oi = t_Vi + R_Vi @ (-t_offset)
#         else:
#             t_Oi = t_prev + R_Vi @ (t_offset)
#         t_prev = t_Oi
#         aligned_traj[i] = t_Oi

#         # Apply rotation correction
#         R_new = R_delta @ R_Vi
#         aligned_rot[i] = R.from_matrix(R_new).as_rotvec()
#     aligned_traj += smpl_traj[0] - aligned_traj[0]

#     if num == "07":
#         plot_traj_2(smpl_traj, aligned_traj, "haha")


#     # # Apply R_delta to all orientations and positions
#     # for i in range(T):
#     #     # rotate orientation
#     #     R_orig = R.from_rotvec(aligned_rot[i]).as_matrix()
#     #     R_new = R_delta @ R_orig
#     #     aligned_rot[i] = R.from_matrix(R_new).as_rotvec()

#     #     # rotate position
#     #     aligned_traj[i] = R_delta @ (aligned_traj[i] - aligned_traj[0]) + smpl_traj[0]



# #     return aligned_rot, aligned_traj

# def slam_to_smpl(slam_traj, slam_rot, smpl_traj, smpl_rot, R_offset, t_offset, num):
#     T = len(slam_traj)

    
#     # Convert SLAM rotation to axis-angle if needed
#     if slam_rot.shape[-1] == 4:
#         slam_rot = slam_rot[:, [1, 2, 3, 0]]  # [x y z w] → [w x y z]
#         slam_rot = R.from_quat(slam_rot).as_rotvec()

#     R_offset = R_offset.as_matrix()

#     aligned_rot = np.zeros((T, 3))
#     aligned_traj = np.zeros((T, 3))

#     # Initial SLAM frame
#     R_slam_prev = R.from_rotvec(slam_rot[0]).as_matrix()
#     R_O0 = R.from_rotvec(smpl_rot[0]).as_matrix()
#     t_slam_prev = slam_traj[0]

#     # Initial pelvis estimate from SLAM
#     R_pelvis_prev = R_offset @ R_slam_prev
#     # R_pelvis_prev = R_slam_prev
#     t_pelvis_prev = t_slam_prev + R_pelvis_prev @ (-t_offset)
#     # t_pelvis_prev = t_slam_prev 


#     # Rotation correction between first SLAM pelvis and SMPL pelvis
#     R_delta = R_O0 @ R_pelvis_prev.T

#     aligned_rot[0] = R.from_matrix(R_delta @ R_pelvis_prev).as_rotvec()
#     aligned_traj = np.zeros((T, 3))


#     aligned_traj[0] = t_pelvis_prev  # Match SMPL root translation


#     for i in range(1, T):
#         R_slam_i = R.from_rotvec(slam_rot[i]).as_matrix()
#         R_rel = R_slam_i @ R_slam_prev.T

#         # Transform relative delta to pelvis frame
#         R_rel_pelvis = R_rel @ R_offset
#         # R_rel_pelvis = R_offset @ R_rel @ R_offset.T

#         # Apply rotation incrementally
#         # R_pelvis_i = R_pelvis_prev @ R_rel
#         R_pelvis_i = R_rel_pelvis @ R_pelvis_prev 
#         # R_pelvis_i = R_pelvis_prev @ R_rel_pelvis

#         # Translation update (accumulated)
#         t_slam_i = slam_traj[i]
#         t_delta = t_slam_i - t_slam_prev
#         t_pelvis_i = t_pelvis_prev + R_pelvis_prev @ t_delta  # approx

#         aligned_rot[i] = R.from_matrix(R_delta @ R_pelvis_i).as_rotvec()
#         aligned_traj[i] = t_pelvis_i

#         # Update for next iteration
#         R_slam_prev = R_slam_i
#         R_pelvis_prev = R_pelvis_i
#         t_slam_prev = t_slam_i
#         t_pelvis_prev = t_pelvis_i
    
#     aligned_traj += smpl_traj[0] - aligned_traj[0]


#     if num == "00":
#         plot_traj_2(smpl_traj, aligned_traj, "aligned traj")
#         # plot_traj_2(smpl_traj, t_pelvis_i, "aligned traj")

#     return aligned_rot, aligned_traj


    


# 3) Then for every frame i, given R_Vi, t_Vi:
def recover_pelvis_pose(R_Vi, t_Vi, R_delta_inv, t_delta_inv):
    # pelvis rotation
    R_Oi = R_Vi @ R_delta_inv
    # pelvis translation
    t_Oi = t_Vi + R_Vi @ t_delta_inv
    return R_Oi, t_Oi




def estimate_rotation_from_displacements(traj1, traj2, threshold=0.01):
    # Use only XY components

    rotvecs = []
    delta1 = np.diff(traj1[:, :2], axis=0)
    delta2 = np.diff(traj2[:, :2], axis=0)

    # Mask to ignore small movement
    mask = (np.linalg.norm(delta1, axis=1) > threshold) & (np.linalg.norm(delta2, axis=1) > threshold)
    delta1, delta2 = delta1[mask], delta2[mask]

    # Center displacements (optional but stabilizes SVD)
    delta1 -= np.mean(delta1, axis=0)
    delta2 -= np.mean(delta2, axis=0)

    # 2D Kabsch
    H = delta1.T @ delta2
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Convert rotation matrix to rotation angle (scalar)
    theta = np.arctan2(R[1, 0], R[0, 0])
    return theta

def mean_2d_rotation(R_batch):
    """
    Args:
        R_batch: np.ndarray of shape (B, 2, 2)

    Returns:
        mean_rotation_matrix: np.ndarray of shape (2, 2)
    """
    # Convert each rotation matrix to an angle
    import ipdb; ipdb.set_trace()
    R_batch = np.array(R_batch) 
    angles = np.arctan2(R_batch[:, 1, 0], R_batch[:, 0, 0])  # (B,)

    # Compute mean angle
    mean_angle = np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))

    # Convert back to rotation matrix
    cos_a = np.cos(mean_angle)
    sin_a = np.sin(mean_angle)
    mean_R = np.array([[cos_a, -sin_a],
                       [sin_a,  cos_a]])
    return mean_R


def estimate_rotations_batched(traj1_batch, traj2_batch, threshold=0.001):
    """
    Estimate optimal 2D rotation for a batch of trajectory pairs.
    
    Args:
        traj1_batch: (B, T, 3) numpy array
        traj2_batch: (B, T, 3) numpy array
        threshold: movement threshold to ignore small displacements

    Returns:
        rotations: (B, 2, 2) numpy array of rotation matrices
    """
    B = traj1_batch.shape[0]
    # rotations = np.zeros((B, 2, 2))
    rotations = []
    for b in range(B):
        rotations.append(estimate_rotation_from_displacements(traj1_batch[b], traj2_batch[b], threshold))

    print(rotations)
    return rotations



def estimate_scale(slam_batch: np.ndarray, smpl_batch: np.ndarray) -> float:
    assert len(slam_batch) == len(smpl_batch)
    scales = []

    for slam, smpl in zip(slam_batch, smpl_batch):

        threshold = 1e-2
        movement = np.linalg.norm(np.diff(smpl, axis=0), axis=1)
        mask = np.insert(movement > threshold, 0, True) 

        # import ipdb; ipdb.set_trace()

        smpl = smpl[mask, :]
        slam = slam[mask, :]
        if mask.sum() < slam_batch.shape[1] * 0.1:
            continue

        len_slam = np.sum(np.linalg.norm(np.diff(slam, axis=0), axis=1))
        len_smpl = np.sum(np.linalg.norm(np.diff(smpl, axis=0), axis=1))
        scales.append(len_smpl / len_slam)

    return scales

def optimize_transform(slam_chunk: np.ndarray, smpl_chunk: np.ndarray, **kwargs) -> Tuple[float, np.ndarray, float]:
    # if slam_chunk.shape != smpl_chunk.shape:
    #     return None, None, None, np.inf
    
    # import ipdb; ipdb.set_trace()

    method = "all_rots"
    method = "global"
    if method == "better":
        init_params = np.array([1.0, 0.0])
        result = minimize(
            get_objective_function("better"),
            init_params,
            args=(slam_chunk, smpl_chunk, kwargs["smpl_rot"], kwargs["t_offset"]),
            method='L-BFGS-B',
            bounds=[(0.01, 10.0)] + [(-np.pi, np.pi)])
            # bounds=[(0.01, 10.0)] + [(-np.pi, np.pi)] * 3)
        if not result.success:
            return None, None, None, np.inf
        scale = result.x[0]
        rotvec = result.x[1]
        # trans = result.x[4:7]
        # return scale, rotvec, trans, result.fun
        return scale, rotvec, result.fun
    else:
        # init_params = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        init_params = np.array([1.0, 0.0, 0.0, 0.0])
        result = minimize(
            get_objective_function(method),
            init_params,
            args=(slam_chunk, smpl_chunk, kwargs["smpl_rot"], kwargs["slam_rot"], kwargs["R_offset"], kwargs["t_offset"]),
            method='L-BFGS-B',
            bounds=[(0.01, 10.0)] + [(-np.pi, np.pi)] * 3)

        if not result.success:
            return None, None, None, np.inf

        scale = result.x[0]
        rotvec = result.x[1:4]
        # trans = result.x[4:7]
        # return scale, rotvec, trans, result.fun
        return scale, rotvec, result.fun

def compute_motion_magnitude(trajectory: np.ndarray) -> float:
    diffs = np.diff(trajectory, axis=0)
    return np.linalg.norm(diffs, axis=1)
    

def optimize_transform_batched(slam_batch: np.ndarray, smpl_batch: np.ndarray, **kwargs) -> Tuple[List[float], List[np.ndarray], List[float]]:
    """
    Batch version of optimize_transform.
    Input shapes:
        slam_batch: (B, T, 3)
        smpl_batch: (B, T, 3)
    Returns:
        scales: list of floats, length B
        rotvecs: list of np.ndarrays, shape (3,)
        errors: list of floats
    """
    B = slam_batch.shape[0]
    scales, rotvecs, errors = [], [], []

    skip_count = 0
    min_motion_threshold = 0.2
    smpl_rot__ = kwargs["smpl_rot"]
    slam_rot__ = kwargs["slam_rot"]

    for i in range(B):
        if kwargs is not None:
            kwargs["smpl_rot"] = smpl_rot__[i]
            kwargs["slam_rot"] = slam_rot__[i]
            
        smpl_motion = compute_motion_magnitude(smpl_batch[i])
        if np.any(smpl_motion > 0.5) or smpl_motion.sum() < min_motion_threshold:
        # if np.any(smpl_motion > 0.5):
            skip_count += 1
            continue
        scale, rotvec, error = optimize_transform(slam_batch[i].numpy(), smpl_batch[i].numpy(), **kwargs)
        scales.append(scale)
        rotvecs.append(rotvec)
        errors.append(error)

    print(f"Total sequences skipped: {skip_count}")
    return scales, rotvecs, errors


def estimate_transform_from_smpl_chunks(
    slam_traj: np.ndarray,
    smpl_chunks: List[np.ndarray],
    chunk_start_indices: List[int],
    segment_size: int = 30,
    overlap: int = 15,
    error_thresh: float = 0.01
) -> Tuple[float, R]:
    """
    Estimate global scale and rotation by aligning SLAM with SMPL chunks locally.
    
    Args:
        slam_traj: Full SLAM trajectory.
        smpl_chunks: List of SMPL (Nx3) arrays.
        chunk_start_indices: Starting indices in SLAM that correspond to the beginning of each SMPL chunk.
        segment_size: Number of frames per window.
        overlap: Number of overlapping frames per window.
        error_thresh: Max allowed objective error per window.
        
    Returns:
        global_scale, global_rotation
    """
    scales, rotations, transs = [], [], []
    errors = np.array([])
    # import ipdb; ipdb.set_trace()

    for chunk, start_idx in zip(smpl_chunks, chunk_start_indices):
        smpl_segs = segment_trajectory(chunk, segment_size, overlap)
        # print(len(smpl_segs))
        slam_chunk = slam_traj[start_idx : start_idx + chunk.shape[0]]
        slam_segs = segment_trajectory(slam_chunk, segment_size, overlap)
        # print(len(slam_segs))

        for slam_seg, smpl_seg in zip(slam_segs, smpl_segs):
            scale, rotvec, error = optimize_transform(slam_seg, smpl_seg, smpl_rot)
            # scale, rotvec, trans, error = optimize_transform(slam_seg, smpl_seg)
            # print("Error: ", error)
            # print(rotvec)
            if error < error_thresh:
                # print("here")
                scales.append(scale)
                rotations.append(R.from_rotvec(rotvec))
                errors = np.append(errors, error)
                # transs.append(trans)

    if not scales:
        raise ValueError("No valid windows passed error threshold.")
    
    # print(errors)
    
    weights = 1 / (errors + 1e-8)**2  # Add epsilon to avoid div by 0
    weights /= weights.sum()         # Normalize to sum to 1

    global_scale = np.median(scales)
    # global_rot = markley_weighted_average(rotations, weights)
    global_rot = R.from_quat(R.concatenate(rotations).mean().as_quat())
    trans = np.mean(transs, axis=0)
    # return global_scale, global_rot, trans
    return global_scale, global_rot

def plot_rots(slam_rot):
    import matplotlib.pyplot as plt
    slam_rot = slam_rot.as_euler("xyz", )

    plt.plot(slam_rot[:, 0], label="Roll")
    plt.plot(slam_rot[:, 1], label="Pitch")
    plt.plot(slam_rot[:, 2], label="Yaw")
    plt.xlabel("Frame")
    plt.ylabel("Angle (degrees)")
    plt.title("Orientation over time")
    plt.legend()
    plt.grid()
    plt.show()



def apply_transform(traj: np.ndarray, scale: float, rot: R) -> np.ndarray:
    if traj.shape[-1] == 3:
        return scale * rot.apply(traj)
        # return scale * traj
    if traj.shape[-1] == 4:
        return rot * traj
    # return scale * traj

# Example usage:
# scale, rot = estimate_transform_from_smpl_chunks(full_slam, smpl_chunks, chunk_start_indices, 30, 15)
# aligned_slam = apply_transform(full_slam, scale, rot)
def combine_rot_aa_and_trans(smpl_chunks):
    """
    Combines SMPL translations and global orientations (rot_aa) from all chunks.

    Args:
        smpl_chunks: List of loaded SMPL chunk npz files, each containing:
                     - 'translation': (T, 3)
                     - 'rot_aa': (T, 3)

    Returns:
        combined_trans: (N, 3) stacked translations
        combined_quats: (N, 4) stacked quaternions in (w, x, y, z)
    """
    all_trans = []
    all_quats = []

    for chunk in smpl_chunks:
        # print(chunk)
        trans = chunk["trans"]       # (T, 3)
        rot_aa = chunk["root_orient"]           # (T, 3) axis-angle

        quats = R.from_rotvec(rot_aa).as_quat()        # (x, y, z, w)
        quats_wxyz = np.concatenate([quats[:, 3:4], quats[:, :3]], axis=1)  # (w, x, y, z)

        all_trans.append(trans)
        all_quats.append(quats_wxyz)

    combined_trans = np.concatenate(all_trans, axis=0)
    combined_quats = np.concatenate(all_quats, axis=0)

    return combined_trans, combined_quats


def get_ate(smpl_gt_trans, smpl_gt_rot, slam_trans, slam_rot):
    import evo
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import file_interface
    from evo.core import sync
    import evo.main_ape as main_ape
    import evo.main_rpe as main_rpe
    from evo.core.metrics import PoseRelation
    from evo.core.units import Unit
    import copy

    # tstamps = [i+1 for i in range(slam_trans.shape[0])]
    # tstamps = np.array(tstamps)

    traj_ref = PoseTrajectory3D(
        positions_xyz=smpl_gt_trans,
        orientations_quat_wxyz=smpl_gt_rot,
        timestamps=np.arange(slam_trans.shape[0]).astype(np.float64))
    
    traj_est = PoseTrajectory3D(
        positions_xyz=slam_trans,
        orientations_quat_wxyz=slam_rot,
        timestamps=np.arange(slam_trans.shape[0]).astype(np.float64))
    
    traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)
    ape_trans_result = main_ape.ape(traj_ref, traj_est, est_name='traj', 
                                    pose_relation=PoseRelation.translation_part, align=False, correct_scale=False)
    print(ape_trans_result)
    rpe_trans_result = main_rpe.rpe(traj_ref, traj_est, est_name='traj', delta=1, delta_unit=Unit.frames,
                                        pose_relation=PoseRelation.point_distance,align=False, correct_scale=False,
                                        pairs_from_reference=True, all_pairs=True)
    print(rpe_trans_result)

