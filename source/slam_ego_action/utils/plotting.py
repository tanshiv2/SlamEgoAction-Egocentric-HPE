
from pathlib import Path
from typing import Iterable, Optional
import re, numpy as np, torch
from aitviewer.configuration import CONFIG as C
from aitviewer.headless import HeadlessRenderer
from aitviewer.renderables.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.scene.camera import PinholeCamera
from aitviewer.utils import path
from aitviewer.renderables.arrows import Arrows
from aitviewer.renderables.lines import Lines
import evo
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface
from evo.core import sync
import evo.main_ape as main_ape
import evo.main_rpe as main_rpe
from evo.core.metrics import PoseRelation
from evo.core.units import Unit
import copy
from scipy.spatial.transform import Rotation as R
from aitviewer.viewer import Viewer
import os
import wandb
ERROR_MARKER_COLOR = (1.0, 0, 0, 1.0)
K = 1.0
MESH_ERR_THR = 0.42
all_smpl_points = []
all_slam_points = []
all_weights = []
from sklearn.linear_model import RANSACRegressor
import numpy as np, numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import RANSACRegressor
from scipy.spatial.transform import Rotation as R
from sklearn.decomposition import PCA
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.linalg import svd
from typing import List, Tuple
from aitviewer.renderables.point_clouds import PointClouds
import tempfile
import shutil


# def umeyama_alignment(source: np.ndarray, target: np.ndarray) -> Tuple[(np.ndarray, float, np.ndarray)]:
#     assert source.shape == target.shape
#     n = source.shape[0]
#     mean_src = np.mean(source, axis=0)
#     mean_tgt = np.mean(target, axis=0)
#     src_centered = source - mean_src
#     tgt_centered = target - mean_tgt
#     cov = tgt_centered.T @ src_centered / n
#     U, D, Vt = svd(cov)
#     S = np.eye(3)
#     if np.linalg.det(U) * np.linalg.det(Vt) < 0:
#         S[(2, 2)] = -1
#     rotation_matrix = U @ S @ Vt
#     scale = np.trace(np.diag(D) @ S) / np.sum(src_centered ** 2)
#     translation = mean_tgt - scale * rotation_matrix @ mean_src
#     return (rotation_matrix, scale, translation)


# def average_rotations(rotations: List[np.ndarray]) -> R:
#     quats = R.from_matrix(rotations).as_quat()
#     avg_quat = R.from_quat(quats).mean()
#     return avg_quat


# def estimate_global_transform(slam_trajs: List[np.ndarray], smpl_trajs: List[np.ndarray], window_size: int=30) -> Tuple[(float, R)]:
#     scales = []
#     rotations = []
#     for slam_seg, smpl_seg in zip(slam_trajs, smpl_trajs):
#         R_i, s_i, _ = umeyama_alignment(slam_seg, smpl_seg)
#         scales.append(s_i)
#         rotations.append(R_i)
#     else:
#         global_scale = np.median(scales)
#         global_rotation = average_rotations(rotations)
#         return (global_scale, global_rotation)


# def apply_global_transform(traj_slam: np.ndarray, global_scale: float, global_rotation: R, t_global: np.ndarray=np.zeros(3)) -> np.ndarray:
#     return global_scale * global_rotation.apply(traj_slam) + t_global


# def segment_trajectory(traj: np.ndarray, window_size: int, step: int) -> List[np.ndarray]:
#     """
#     Segments a trajectory into overlapping windows.
#     """
#     segments = []
#     for i in range(0, len(traj) - window_size + 1, step):
#         segments.append(traj[i[:i + window_size]])
#     else:
#         return segments


# def align_slam_to_smpl(full_slam: np.ndarray, full_smpl: np.ndarray, window_size: int=30, step: int=10) -> np.ndarray:
#     """
#     Performs full pipeline: segment trajectories, estimate global transform, apply to SLAM.
#     """
#     slam_segments = segment_trajectory(full_slam, window_size, step)
#     smpl_segments = segment_trajectory(full_smpl, window_size, step)
#     global_scale, global_rotation = estimate_global_transform(slam_segments, smpl_segments)
#     t_global = np.mean(full_smpl, axis=0) - global_scale * global_rotation.apply(np.mean(full_slam, axis=0))
#     aligned_slam = apply_global_transform(full_slam, global_scale, global_rotation, t_global)
#     return aligned_slam


# def align_direction_to_x_axis(trajectory):
#     xy_trajectory = trajectory[(None[:None], None[:2])]
#     pca = PCA(n_components=2)
#     pca.fit(xy_trajectory)
#     direction = pca.components_[0]
#     if direction[0] < 0:
#         direction *= -1
#     angle = np.arctan2(direction[1], direction[0])
#     rot_z = R.from_euler("z", -angle)
#     return (
#      rot_z.apply(trajectory), rot_z)


# def align_smpl_to_ground(smpl_trajectory, root_orient_aa=None):
#     ransac = RANSACRegressor()
#     ransac.fit(smpl_trajectory[(None[:None], None[:2])], smpl_trajectory[(None[:None], 2)])
#     plane_normal = np.array([ransac.estimator_.coef_[0], ransac.estimator_.coef_[1], -1])
#     plane_normal = plane_normal / np.linalg.norm(plane_normal)
#     if np.dot(plane_normal, np.array([0, 0, 1])) < 0:
#         plane_normal *= -1
#     ground_up = np.array([0, 0, 1])
#     cos_angle = np.dot(plane_normal, ground_up)
#     angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
#     axis = np.cross(plane_normal, ground_up)
#     axis = axis / np.linalg.norm(axis)
#     rotation = R.from_rotvec(axis * angle)
#     aligned_smpl_trajectory = rotation.apply(smpl_trajectory)
#     root_orient_aa = np.array([0, 0, 0]) if root_orient_aa is None else rotation.apply(root_orient_aa)
#     offset = torch.Tensor(aligned_smpl_trajectory[(0, None[:None])]) - smpl_trajectory[(0, None[:None])]
#     aligned_smpl_trajectory = torch.Tensor(aligned_smpl_trajectory) - offset
#     return aligned_smpl_trajectory


import numpy as np

# def weighted_umeyama(X, Y, weights):
#     """
#     Weighted Umeyama alignment.
#     Inputs:
#         X: (N, D) numpy array of source points (e.g., SMPL traj)
#         Y: (N, D) numpy array of target points (e.g., SLAM traj)
#         weights: (N,) numpy array of weights
#     Returns:
#         s: scalar (scale)
#         R: (D, D) rotation matrix
#         t: (D, 1) translation vector
#     """
#     assert X.shape == Y.shape
#     N, D = X.shape
#     weights = np.array(weights).reshape(-1)
#     assert weights.shape[0] == N
#     weights = weights / np.sum(weights)
#     mean_X = np.sum((weights[(None[:None], None)] * X), axis=0)
#     mean_Y = np.sum((weights[(None[:None], None)] * Y), axis=0)
#     Xc = X - mean_X
#     Yc = Y - mean_Y
#     cov = np.dot((weights[(None[:None], None)] * Xc).T, Yc)
#     U, D_svd, Vt = np.linalg.svd(cov)
#     V = Vt.T
#     S = np.eye(D)
#     if np.linalg.det(U) * np.linalg.det(V) < 0:
#         S[(-1, -1)] = -1
#     R = np.dot(U, np.dot(S, V.T))
#     var_X = np.sum(weights * np.sum((Xc ** 2), axis=1))
#     scale = np.trace(np.dot(np.diag(D_svd), S)) / var_X
#     t = mean_Y - scale * R.dot(mean_X)
#     return (
#      scale, R, t)


def normalize(v):
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        return v
    return v / norm


def compute_orientations(trajectory, R0):
    """
    Update global orientations based on trajectory and lever arm offset.

    Parameters:
        trajectory (List[np.ndarray]): List of 3D trajectory positions (global space).
        offset (np.ndarray): Lever arm from root to trajectory in local space.
        R0 (Rotation): Initial global orientation as scipy Rotation object.
        forward_vector (np.ndarray): Forward direction in local space.

    Returns:
        List[Rotation]: List of updated global orientations.
    """
    orientations = [R0.numpy()]
    R0 = R.from_rotvec(R0)
    root_positions = []
    offset = np.array([0.0153464, -0.01326442, 0.10120802])
    # offset = offset[[0, 2, 1]] * [1, 1, -1]  # Adjust for y-z flip if needed

    # Compute first root position
    print(trajectory.shape)
    # trajectory = trajectory[:, [0, 2, 1]] * [1, 1, -1]  # Adjust for y-z flip if needed
    # trajectory = trajectory[:, torch.tensor([0, 2, 1])] * torch.tensor([1, 1, -1], device=trajectory.device)
    print(trajectory)
    

    root0 = trajectory[0] - R0.apply(offset)
    root_positions.append(root0)

    current_rot = R0
    current_root = root0
    # import ipdb; ipdb.set_trace()

    

    for i in range(1, len(trajectory)):
        traj_point = trajectory[i]

        # Desired world direction: from current root to next trajectory point
        desired_world_dir = traj_point - current_root
        desired_world_dir = normalize(desired_world_dir)

        # Current offset in world space
        current_offset_world = current_rot.apply(offset)
        current_offset_dir = normalize(current_offset_world)

        # Compute rotation needed to rotate offset_dir -> desired_dir
        axis = np.cross(current_offset_dir, desired_world_dir)
        dot = np.clip(np.dot(current_offset_dir, desired_world_dir), -1.0, 1.0)
        angle = np.arccos(dot)

        if np.linalg.norm(axis) > 1e-5:
            axis = normalize(axis)
            delta_rot = R.from_rotvec(angle * axis)
        else:
            delta_rot = R.identity()

        # Update orientation
        current_rot = delta_rot * current_rot
        orientations.append(current_rot.as_rotvec())

        # Update root position using new orientation
        current_offset_world = current_rot.apply(offset)
        current_root = traj_point - current_offset_world
        root_positions.append(current_root)

    return orientations, root_positions
    


def visualize_mesh_error(poses_gt, poses_hat, ego_poses_pred, betas, smpl_layer, rgb=(0.62, 0.62, 0.62),
                         trans_gt: Optional[torch.Tensor] = None,
                         trans_hat: Optional[torch.Tensor] = None,
                         ego_trans_pred: Optional[torch.Tensor] = None,
                         root_orient_aa_gt: Optional[torch.Tensor] = None,
                         root_orient_aa_hat: Optional[torch.Tensor] = None,
                         ego_root_orient_pred: Optional[torch.Tensor] = None
                         ):
    """
    visualizes the mesh error between the predicted and the ground-truth SMPL meshes.
    """
    vertices_gt, joints_gt = smpl_layer(betas=betas, poses_body=poses_gt)
    vertices, joints = smpl_layer(betas=betas, poses_body=poses_hat)
    vertices_ego, joints_ego = smpl_layer(betas=betas, poses_body=ego_poses_pred)

    frame_size = min(vertices.size(0), vertices_gt.size(0))
    mesh_err = torch.norm(vertices[:frame_size] - vertices_gt[:frame_size], dim=-1)
    color_coef = torch.min(torch.ones_like(mesh_err), K * mesh_err)

    rgba = rgb + (1.0,)
    vertices_rgba_gt = torch.stack(
        [color_coef * (ERROR_MARKER_COLOR[i] - rgba[i]) + rgba[i] for i in range(len(rgba))]).permute(1, 2, 0)
    
    rgba = (0.3, 0.3, 0.5, 1.0)
    vertices_rgba = torch.stack(
        [color_coef * (ERROR_MARKER_COLOR[i] - rgba[i]) + rgba[i] for i in range(len(rgba))]).permute(1, 2, 0)
    

    rgba = (0.3, 0.5, 0.3, 1.0)
    vertices_rgba_ego = torch.stack(
        [color_coef * (ERROR_MARKER_COLOR[i] - rgba[i]) + rgba[i] for i in range(len(rgba))]).permute(1, 2, 0)
    
    

    
    poses_madeup, root_pos = compute_orientations(trans_hat, ego_root_orient_pred[0])
    # print(poses_madeup)
    # Convert all elements to numpy arrays first (if tensor, convert to numpy)
    poses_np = np.stack([x.numpy() if isinstance(x, torch.Tensor) else x for x in poses_madeup])

    # Then convert to a single torch tensor
    poses_tensor = torch.tensor(poses_np, dtype=torch.float32)
    poses_madeup = torch.Tensor(poses_madeup)
    print(root_orient_aa_hat.shape)
    print(poses_madeup.shape)

    t_offset = torch.tensor([0.0153464, -0.01326442, 0.10120802], device=poses_hat.device)
    rotations, translation = slam_to_smpl(trans_hat.numpy(), root_orient_aa_hat, ego_trans_pred.numpy(), ego_root_orient_pred, t_offset.numpy(), "01") 

    # import ipdb; ipdb.set_trace()
    old_ro = R.from_rotvec(root_orient_aa_hat.numpy()).as_matrix()
    new_ro = R.from_rotvec(root_orient_aa_hat.numpy()).as_matrix()
    deltas = np.zeros((old_ro.shape[0], 3, 3), dtype=np.float32)

    # for i in range(0, old_ro.shape[0]):
    #     if i == 0:
    #         deltas[i] = old_ro[0].T @ old_ro[0]
    #     else:
    #         deltas[i] = old_ro[i-1].T @ old_ro[i]
    
    R_align = np.array([
            [0, 0, -1],
            [0, 1, 0],
            [-1, 0, 0]
        ])
    # r_align = R.from_matrix(R_align).as_matrix()
    # deltas_align = deltas @ r_align
    # # new_ro = old_ro @ deltas_align.transpose(0, 2, 1)
    # new_ro[0] = old_ro[0]
    # new_ro[1:] = deltas_align[1:] @ old_ro[1:]
    # new_ro = R.from_matrix(new_ro).as_rotvec()
    # root_orient_aa_hat = torch.tensor(new_ro, device=root_orient_aa_hat.device)
    new_ro[0] = old_ro[0]

    for i in range(1, old_ro.shape[0]):
        # delta from previous frame to current
        delta = old_ro[i - 1].T @ old_ro[i]  # R_rel = R_prev.T @ R_curr

        # apply alignment INTRINSICALLY (local frame)
        delta_aligned = delta @ R_align

        # apply relative rotation to previous new_rot
        new_ro[i] = new_ro[i - 1] @ delta_aligned
        # new_ro[i] = delta_aligned.transpose(0,1) @ new_ro[i - 1]
        
    new_ro = R.from_matrix(new_ro).as_rotvec()
    # root_orient_aa_hat = torch.tensor(new_ro, device=root_orient_aa_hat.device)


    # Step 1: Convert to Euler angles
    smpl_rot = R.from_rotvec(ego_root_orient_pred).as_euler('XYZ')  # (3,) Euler
    slam_rot = R.from_rotvec(root_orient_aa_hat).as_euler('XYZ')  # or from_rotvec if in that form

    # import ipdb; ipdb.set_trace()
    # Step 2: Replace heading (Y-axis)
    corrected_euler = smpl_rot.copy()
    corrected_euler[:, 1] = slam_rot[:, 1]  # Replace Y rotation only

    # Step 3: Convert back to rotvec or matrix
    new_rotvec = R.from_euler('XYZ', corrected_euler).as_rotvec()

    # Display the SMPL ground-truth with a semi-transparent mesh so we can see the IMUs.
    smpl_seq = SMPLSequence(poses_body=poses_hat, smpl_layer=smpl_layer, betas=betas,
                            trans=trans_hat,
                            # trans=translation,
                            # poses_root=poses_madeup,
                            # poses_root=root_orient_aa_hat,
                            poses_root=new_rotvec,
                            # poses_root=rotations,
                            z_up=True)
    print(torch.mean(mesh_err))
    smpl_seq.name = "debug vis"
    smpl_seq.mesh_seq.vertex_colors = vertices_rgba.cpu().numpy()

    smpl_seq_ego = SMPLSequence(poses_body=ego_poses_pred, betas=betas, smpl_layer=smpl_layer,
                               trans=ego_trans_pred,
                               poses_root=ego_root_orient_pred,
                               z_up=True
                               )
    smpl_seq_ego.name = "debug vis ego"
    smpl_seq_ego.mesh_seq.vertex_colors = vertices_rgba_ego.cpu().numpy()


    if trans_gt is not None:
        trans_gt = torch.tensor([2, 0, 0], device=trans_gt.device).repeat(poses_gt.shape[0], 1) + trans_gt
    else:
        trans_gt = torch.tensor([2, 0, 0], device=poses_gt.device).repeat(poses_gt.shape[0], 1)
    smpl_seq_gt = SMPLSequence(poses_body=poses_gt, betas=betas, smpl_layer=smpl_layer,
                               trans=trans_gt,
                               poses_root=root_orient_aa_gt,
                               z_up=True
                               )

    # save the gt and jpz smpl npz
    save_path = Path("../outputs")
    npz_count = len(list(save_path.glob("*.npz")))
    save_path.mkdir(exist_ok=True, parents=True)
    np.savez(save_path / f"smpl_gt_{npz_count}.npz",
             poses=poses_gt.cpu().numpy(),
             root_orient=root_orient_aa_gt.cpu().numpy(),
             trans=trans_gt.cpu().numpy(),
             betas=betas.cpu().numpy(),
             gender=smpl_layer.bm.gender,
             )

    np.savez(save_path / f"smpl_hat_{npz_count}.npz",
             poses=poses_hat.detach().cpu().numpy(),
             root_orient=root_orient_aa_hat.detach().cpu().numpy(),
             trans=trans_hat.detach().cpu().numpy(),
             betas=betas.cpu().numpy(),
             gender=smpl_layer.bm.gender
             )


    return (smpl_seq_gt, smpl_seq, smpl_seq_ego), joints, vertices

# def visualize_mesh_error(poses_gt, poses_hat, betas, smpl_layer, rgb=(0.62, 0.62, 0.62), trans_gt: Optional[torch.Tensor]=None, trans_hat: Optional[torch.Tensor]=None, root_orient_aa_gt: Optional[torch.Tensor]=None, root_orient_aa_hat: Optional[torch.Tensor]=None):
#     """
#     visualizes the mesh error between the predicted and the ground-truth SMPL meshes.
#     """
#     # import ipdb; ipdb.set_trace()
#     vertices_gt, joints_gt = smpl_layer(betas=betas, poses_body=poses_gt)
#     vertices, joints = smpl_layer(betas=betas, poses_body=poses_hat)
#     frame_size = min(vertices.size(0), vertices_gt.size(0))
#     mesh_err = torch.norm((vertices[:frame_size] - vertices_gt[:frame_size]), dim=-1)
#     color_coef = torch.min(torch.ones_like(mesh_err), K * mesh_err)
#     rgba = rgb + (1.0, )
#     vertices_rgba = torch.stack([color_coef * (ERROR_MARKER_COLOR[i] - rgba[i]) + rgba[i] for i in range(len(rgba))]).permute(1, 2, 0)
#     smpl_seq = SMPLSequence(poses_body=poses_hat, smpl_layer=smpl_layer, betas=betas, trans=trans_hat,
#       poses_root=root_orient_aa_hat,
#       z_up=True)
#     print(torch.mean(mesh_err))
#     smpl_seq.name = "debug vis"
#     smpl_seq.mesh_seq.vertex_colors = vertices_rgba.cpu().numpy()
#     if trans_gt is not None:
#         trans_gt = torch.tensor([2, 0, 0], device=(trans_gt.device)).repeat(poses_gt.shape[0], 1) + trans_gt
#     else:
#         trans_gt = torch.tensor([2, 0, 0], device=(poses_gt.device)).repeat(poses_gt.shape[0], 1)
#     smpl_seq_gt = SMPLSequence(poses_body=poses_gt, betas=betas, smpl_layer=smpl_layer, trans=trans_gt,
#       poses_root=root_orient_aa_gt,
#       z_up=True)
#     save_path = Path("./examples/smpl/")
#     npz_count = len(list(save_path.glob("*.npz")))
#     save_path.mkdir(exist_ok=True, parents=True)
#     np.savez((save_path / f"smpl_gt_{npz_count}.npz"), poses=(poses_gt.cpu().numpy()),
#       root_orient=(root_orient_aa_gt.cpu().numpy()),
#       trans=(trans_gt.cpu().numpy()),
#       betas=(betas.cpu().numpy()),
#       gender=(smpl_layer.bm.gender))
#     np.savez((save_path / f"smpl_hat_{npz_count}.npz"), poses=(poses_hat.detach().cpu().numpy()),
#       root_orient=(root_orient_aa_hat.detach().cpu().numpy()),
#       trans=(trans_hat.detach().cpu().numpy()),
#       betas=(betas.cpu().numpy()),
#       gender=(smpl_layer.bm.gender))
#     return (
#      (
#       smpl_seq_gt, smpl_seq), joints)


def visualize_single_mesh(poses, betas, smpl_layer, rgb=(0.62, 0.62, 0.62), trans: Optional[torch.Tensor]=None, root_orient_aa: Optional[torch.Tensor]=None):
    """
    Visualizes a single mesh using the SMPL model.
    """
    vertices, joints = smpl_layer(betas=betas, poses_body=poses)
    smpl_seq = SMPLSequence(poses_body=poses, smpl_layer=smpl_layer, betas=betas, trans=trans,
      poses_root=root_orient_aa,
      z_up=True)
    smpl_seq.name = "single mesh vis"
    return (
     smpl_seq, joints)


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


def render_smpl_sequences(smpl_sequences: Iterable[SMPLSequence], renderer: HeadlessRenderer, ku_slam, smpl_traj, trans_gt, smpl_global_orient, smpl_trans, vertices, num, **kwargs):
    pred_traj = np.load("reconstructions/experiments/subject001/s1/Pelvis_anonymized_2k/pred_Pelvis.npz")["positions_xyz"]
    frames = pred_traj.shape[0]
    pred_traj = np.expand_dims(pred_traj, axis=0)
    est_traj_line = Lines(lines=pred_traj, name="Estimated trajectory", mode="line_strip", color=(1.0,
                                                                                                  1.0,
                                                                                                  1.0,
                                                                                                  1.0), r_tip=0.005, r_base=0.001)
    smpl_traj = smpl_traj[:, [0, 2, 1]] * [1, 1, -1]
    diff = compute_direction_vectors(smpl_traj)
    print(diff)
    print(smpl_traj)
    offset = np.array([0.0153464, -0.01326442, 0.10120802])
    offset_traj = offset[[0, 2, 1]] * [1, 1, 1]
    offset_line = smpl_traj - (R.from_rotvec(smpl_global_orient[0]).as_matrix() @ offset_traj)

    # import ipdb; ipdb.set_trace()
    closest_indices = torch.tensor([5723, 8417, 5615, 8416, 5722, 5946, 8419, 8233, 5725, 5511, 7160, 8232,
        4425, 4424, 7161, 4320, 5510, 4422, 7158, 8235])
    # plot_vertices = np.array(vertices[:, closest_indices, :])
    plot_vertices = np.array(vertices)
    # import ipdb; ipdb.set_trace()
    plot_vertices = plot_vertices[:, :, [0, 2, 1]] * [1, 1, 1]
    # ptc_amass = PointClouds(plot_vertices, z_up=True)
    # renderer.scene.add(ptc_amass)
    # smpl_seq_trans = np.array(smpl_sequences[1].trans)[:, [0, 2, 1]] * [1, 1, -1]
    # smpl_seq_trans = np.array(smpl_sequences[1].trans)
    smpl_seq_trans = smpl_sequences[1].joints[:, 0, :] + np.array(smpl_sequences[1].trans)
    # smpl_seq_trans = np.array(smpl_seq_trans)[:, [0, 2, 1]] * [1, 1, 1]

    plot_vertices += smpl_seq_trans[:, None, :]
    # plot_vertices = plot_vertices[:, :, [0, 2, 1]] * [1, 1, 1]

    # ptc_amass_ = PointClouds(plot_vertices, z_up=True)
    # import ipdb; ipdb.set_trace()
    # ptc_amass_ = PointClouds(smpl_sequences[1].joints[:, 0, :].reshape(50, 1, 3) + np.array(smpl_sequences[1].trans).reshape(50, 1, 3), z_up=True)
    ptc_amass_ = PointClouds(smpl_sequences[1].vertices[:, [5615], :], z_up=True)
    # renderer.scene.add(ptc_amass_)


    # Convert to tensors
    # colors = torch.tensor([[1., 0., 0., 0.5]]).repeat(len(smpl_traj), 1)  # red arrows

    # Create ArrowSequence
    arrow_seq = Arrows(
        smpl_traj,
        smpl_global_orient.numpy(),
        color=(1., 0., 0., 0.5),
        # r_base=length / 10,
        # r_head=2 * length / 10,
        # p=0.25,
        name="Normals",
    )

    # import ipdb; ipdb.set_trace()
    # renderer.scene.add(arrow_seq)
        
    smpl_traj = np.expand_dims(smpl_traj, axis=0)
    smpl_traj_line = Lines(lines=smpl_traj, name="SLAM trajectory", mode="line_strip", color=(0.0,
                                                                                              0.0,
                                                                                              1.0,
                                                                                              1.0), r_tip=0.001, r_base=0.01)
    renderer.scene.add(smpl_traj_line)

    # offset_traj = np.expand_dims(offset_line, axis=0)
    # offset_traj_line = Lines(lines=offset_traj, name="Offset trajectory", mode="line_strip", color=(0.0,
    #                                                                                                   1.0,
    #                                                                                                   0.0,
    #                                                                                                   1.0), r_tip=0.001, r_base=0.01)
    # renderer.scene.add(offset_traj_line)
    # import ipdb; ipdb.set_trace()
    smpl_trans = smpl_trans.numpy()[:, [0, 2, 1]] * [1, 1, -1]
    smpl_trans = np.expand_dims(smpl_trans, axis=0)
    smpl_trans_line = Lines(lines=smpl_trans, name="SMPL trajectory", mode="line_strip", color=(0.0,
                                                                                              1.0,
                                                                                              0.0,
                                                                                              1.0), r_tip=0.001, r_base=0.01)
    renderer.scene.add(smpl_trans_line)


    trans_gt = trans_gt[:, [0, 2, 1]] * torch.tensor([1, 1, -1])
    trans_gt = np.expand_dims(trans_gt, axis=0)
    trans_gt_line = Lines(lines=trans_gt, name="trans_gt line", mode="line_strip", color=(1.0,
                                                                                          0.0,
                                                                                          0.0,
                                                                                          1.0), r_tip=0.001, r_base=0.01)
    renderer.scene.add(trans_gt_line)
    for seq in smpl_sequences:
        renderer.scene.add(seq)
        # renderer.scene.add(smpl_seq_trans)
    
    targets_stack = torch.stack([seq.trans for seq in smpl_sequences], dim=0)
    targets = torch.mean(targets_stack, dim=0)
    targets = torch.matmul(torch.tensor([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]], device=(targets.device)).float(), targets.transpose(0, 1))
    targets = targets.transpose(0, 1)
    targets = targets - torch.tensor([0, 0.5, 0], device=(targets.device))
    target_dist_norm = torch.norm((targets_stack.max(dim=0).values - targets_stack.min(dim=0).values), dim=(-1))
    target_dist_norm[target_dist_norm <= 2.0] = 2.0
    positions = targets + torch.tensor([0, 0.5, 2.0], device=(targets.device)).repeat(targets.shape[0], 1) * target_dist_norm.unsqueeze(1)
    targets = targets.detach().cpu().numpy()
    positions = positions.detach().cpu().numpy()
    camera = PinholeCamera(positions, targets, 1280, 720, viewer=renderer)
    
    if num == 137:
        renderer.run()

    # if kwargs["num"] == 24:
    #     renderer.run()

    # renderer.run()
    # renderer.scene.add(camera)
    # renderer.set_temp_camera(camera)
    # (renderer.save_video)(**kwargs)
    for seq in smpl_sequences:
        renderer.scene.remove(seq)
        renderer.scene.remove(camera)

    renderer.scene.remove(smpl_traj_line)
    renderer.scene.remove(trans_gt_line)
    renderer.scene.remove(smpl_trans_line)
    # renderer.scene.remove(offset_traj_line)


def extract_number(s):
    match = re.search("\\d+", s)
    if match:
        return int(match.group())
    return -1


def slam_to_smpl(slam_traj, slam_rot, smpl_traj, smpl_rot, t_offset, num):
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

    t_V0 = R_O0 @ t_offset + t_O0
    # plot_lever_arm(smpl_traj[0], t_V0)

    offsets = t_V0 - slam_traj[0]
    slam_traj += offsets

    # 2) Compute the constant offset H_Δ and its inverse:
    R_delta   = R_O0.T @ R_V0
    t_delta   = R_O0.T @ (t_V0 - t_O0)

    # Inverse offset:
    R_delta_inv = R_delta.T
    t_delta_inv = - R_delta_inv @ t_delta

    rotations, translations = np.zeros((vertex_poses, 3)), np.zeros((vertex_poses, 3))

    R_align = np.array([
            [0, 0, 1],
            [0, 1, 0],
            [-1, 0, 0]
        ])  # shape (3, 3) 
    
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

    for i in range(vertex_poses):
        # SLAM frame's orientation and translation at time i
        R_Vi = R.from_rotvec(slam_rot[i]).as_matrix()
        t_Vi = slam_traj[i]

        # At frame 0, establish the "virtual sensor" offset
        if i == 0:
            R_O0 = R.from_rotvec(smpl_rot[0]).as_matrix()
            t_O0 = smpl_traj[0]
            t_V0 = R_O0 @ t_offset + t_O0

            offset = t_V0 - t_Vi
            slam_traj += offset  # align SLAM to virtual sensor
            t_Vi = slam_traj[i]

        # For every frame, infer pelvis from sensor pose
        # This is the *direct* transform: invert local lever arm transform
        # Get# Get full rotation matrix

        # Extract yaw angle (rotation around Z)
        # pitch = -np.arcsin(R_Vi[2, 0])  # sin(pitch) = -R[2,0]

        # # Optional: clamp pitch to [-pi/2, pi/2] to avoid invalid arcsin due to numerical errors
        # pitch = np.clip(pitch, -np.pi/2, np.pi/2)

        # # Create a pure Y-axis rotation matrix
        # R_pitch_only = R.from_euler('y', pitch).as_matrix()
        # # Apply lever arm correction
        # R_Vi_fixed = R_pitch_only @ R_delta_inv

        # Apply the lever arm correction to the full rotation matrix
        R_Vi_fixed = R_Vi @ R_delta_inv
        
        R_Oi = R_Vi_fixed # Assume sensor and pelvis aligned in rotation
        R_Oi = np.einsum('ij,jk,kl->il', R_align, R_Oi, R_align.T)
        # R_2 =  np.array([
        #     [-1, 0, 0],
        #     [0, 0, 1],
        #     [0, -1, 0]
        # ])

        # # 2. Rotate -90° around X (Z-up → Y-up)
        # R_fix_1 = R.from_euler('x', -90, degrees=True).as_matrix()

        # # 3. Rotate +90° around X
        # R_fix_2 = R.from_euler('x', 90, degrees=True).as_matrix()

        # 4. Rotate -90° around Y
        R_fix_3 = R.from_euler('y', -90, degrees=True).as_matrix()

        # # 5. Rotate +90° around Z
        R_fix_4 = R.from_euler('z', 90, degrees=True).as_matrix()

        R_Oi = R_fix_4 @ R_fix_3 @ R_Oi
        t_Oi = t_Vi - R_Oi @ t_offset



        # R_Oi = R_Oi @ R_2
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


    
    return rotations, translations

    


if __name__ == "__main__":
    
    logger = wandb.init(
        project="slam_ego_action", name="smpl_vis", entity="tanshiv2",
        config={
            'run_animations': True, 
            'scene_fps': 10, 
            'playback_fps': 10, 
            'device': 'cpu'
        }
    )
    # Your config can be set here in wandb and passed to your code
    # C.update_conf(wandb.config)
    C.update_conf({
     'run_animations': True, 
     'scene_fps': 10, 
     'playback_fps': 10, 
     'device': '"cpu"'})
    smpl = np.load("", allow_pickle=True)
    # renderer = HeadlessRenderer()
    renderer = Viewer()
    renderer.window_size = (640, 360)

    start_gt = 0
    vit_pred = Path("reconstructions/align_to_smpl_batch_1200_max_age_25")
    npz_files = sorted([f for f in vit_pred.rglob("*.npz") if f.is_file()],
      key=(lambda f: (
     f.parts[-4],
     f.parts[-3],
     extract_number(f.parts[-2]),
     f.name)))
    
    
    smpl_chunks = Path("gt_path")
    smpl_files = sorted([f for f in smpl_chunks.rglob("fixed*.npz") if f.is_file()],
      key=(lambda f: (
     f.parts[-4],
     f.parts[-3],
     extract_number(f.parts[-2]),
     f.name)))
    gender = smpl["gender"].item()
    smplx_layer = SMPLLayer(model_type="smplx", gender=gender)
    print(npz_files)
    slam_traj = np.load("reconstructions/experiments/subject001/s1/Pelvis_anonymized_2k/pred_Pelvis.npz")
    smpl_idx = 0
    prev_seq_id = None
    for i, file in enumerate(npz_files):
        while Path(*Path(file).parts[-4:-1]) != Path(*Path(smpl_files[smpl_idx]).parts[-4:-1]):
            smpl_idx += 1
            if Path(*Path(file).parts[-4:-2]) == Path(*Path(smpl_files[smpl_idx]).parts[-4:-2]):
                break
        
        path_parts = Path(file).parts
        seq_id = os.path.join(path_parts[-4], path_parts[-3])
        if seq_id != prev_seq_id:
            start_gt = 0
            prev_seq_id = seq_id
        smpl = np.load(smpl_files[smpl_idx])
        smpl_pred = np.load(file, allow_pickle=True)
        ego_smpl_path = Path("labelled_test_data_path") / Path(*Path(file).parts[-4:-1]) / "prediction.npz"
        ego_smpl = np.load(ego_smpl_path)

        start_idx = 0
        length = smpl_pred["translation"].shape[0]
        poses = torch.from_numpy(smpl["poses"][:, 3:66][::3]).float()
        beta = torch.Tensor(smpl["betas"][np.newaxis])
        transl_gt = torch.Tensor(smpl["trans"][::3])
        root_orient = torch.Tensor(smpl["poses"][:, :3][::3])
        poses_pred = torch.Tensor(smpl_pred["joint_angles_aa"])
        transl_pred = torch.Tensor(smpl_pred["translation"])
        root_orient_pred = torch.Tensor(smpl_pred["root_ori_aa"])
        import sys
        # if i == 7:
        #     print(ego_root_orient_pred)
        #     print(root_orient_pred)
        #     sys.exit()

        # print(root_orient_pred)
        ego_poses_pred = torch.Tensor(ego_smpl["joint_angles_aa"])
        # print(ego_poses_pred.shape)
        # print(root_orient_pred)
        ego_transl_pred = torch.Tensor(ego_smpl["translation"])
        ego_root_orient_pred = torch.Tensor(ego_smpl["root_ori_aa"])
        

        # transl_pred_new = align_smpl_to_ground(transl_pred, root_orient_pred)
        traj_slam_new = None
        root_orient_pred = torch.Tensor(smpl_pred["root_ori_aa"])
        
        if poses.shape[0] != poses_pred.shape[0]:
            continue

        seqs, joints, vertices = visualize_mesh_error(poses, poses_pred, ego_poses_pred, beta, smplx_layer, trans_gt=transl_gt,
            trans_hat=(torch.Tensor(transl_pred)),
            ego_trans_pred=(torch.Tensor(ego_transl_pred)),
            root_orient_aa_gt=root_orient,
            root_orient_aa_hat=(torch.Tensor(root_orient_pred)),
            ego_root_orient_pred=(torch.Tensor(ego_root_orient_pred)))
        # Inside the loop where you process each file
        render_smpl_sequences(seqs, renderer, traj_slam_new, (smpl_pred["translation"]), transl_gt, ego_root_orient_pred, ego_transl_pred, vertices,  num=i, output_fps=10, video_dir="lala", ensure_no_overwrite=False)

        # with tempfile.TemporaryDirectory() as tmpdirname:
        #     tmp_video_path = Path(tmpdirname) / f"smpl_a_{start_gt}.mp4"
        # # video_dir = Path("data/reconstructions") / Path(*Path(file).parts[-4:-1]) / Path("smpl_a_{}.mp4".format(start_gt))
        #     render_smpl_sequences(seqs, renderer, traj_slam_new, (smpl_pred["translation"]), transl_gt, ego_root_orient_pred, ego_transl_pred, vertices,  num=i, output_fps=10, video_dir=(str(tmp_video_path)), ensure_no_overwrite=False)
        #     # Optionally log to wandb
        #     wandb.log({
        #         "step": i,
        #         "video": wandb.Video(str(tmp_video_path), fps=10, format="mp4")
        #     })
        start_gt = length + start_gt

        # wandb.close()
