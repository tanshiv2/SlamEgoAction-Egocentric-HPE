import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from typing import List, Tuple
from pathlib import Path
import re
# from plotting import align_smpl_to_ground
import argparse
from sklearn.linear_model import RANSACRegressor
import torch
import sys
sys.path.append('droid_slam')
import os
import evo

def align_smpl_to_ground(smpl_trajectory, root_orient_aa=None):
    # Fit a plane to the data using RANSAC
    ransac = RANSACRegressor()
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
    cos_angle = np.dot(plane_normal, ground_up)  # Dot product
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))  # Clip to avoid numerical issues

    # Compute the axis of rotation (cross product of the two vectors)
    axis = np.cross(plane_normal, ground_up)
    axis = axis / np.linalg.norm(axis)  # Normalize the axis

    # Create a rotation matrix for the computed axis and angle
    rotation = R.from_rotvec(axis * angle)
    # rotation = R.from_euler('y', angle)
    # rotation_2 = R.from_euler('x', angle)

    # Apply the rotation to the entire trajectory
    aligned_smpl_trajectory = rotation.apply(smpl_trajectory)
    # aligned_smpl_trajectory, dir_rotation = align_direction_to_x_axis(aligned_smpl_trajectory)


    # root_orient_aa = np.array([0, 0, 0]) if root_orient_aa is None else rotation.apply(root_orient_aa)
    # root_orient_aa = rotation * root_orient_aa

    if root_orient_aa is not None:
        # Convert root_orient_aa (axis-angle rotations) to Rotation objects
        # root_rot = R.from_rotvec(root_orient_aa)

        # Apply the ground alignment rotation to each root orientation
        # root_orient_aa = rotation * root_orient_aa # This applies the rotation to each of the 663 rotations
        pass

        # Convert the rotated root orientations back to axis-angle representation
        # root_orient_aa = rotated_root.as_rotvec()

    offset = torch.Tensor(aligned_smpl_trajectory[0, :]) - smpl_trajectory[0, :]
    aligned_smpl_trajectory = torch.Tensor(aligned_smpl_trajectory) - offset


    return aligned_smpl_trajectory, root_orient_aa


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


def objective(params, traj_slam: np.ndarray, traj_smpl: np.ndarray) -> float:
    scale = params[0]
    rotvec = params[1:4]
    # trans = params[4:7]
    # traj_aligned = transform_traj(traj_slam, scale, rotvec, trans)
    traj_smpl = traj_smpl - traj_smpl[0, :]  # Align SMPL to origin
    traj_slam = traj_slam - traj_slam[0, :]  # Align SLAM to origin

    # diff_slam = np.linalg.norm(np.diff(traj_aligned, axis=0), axis=1)
    # diff_smpl = np.linalg.norm(np.diff(traj_smpl, axis=0), axis=1)
    # difference = np.mean((diff_slam - diff_smpl)**2)
    # print(difference)

    rot = R.from_rotvec(rotvec).as_matrix()
    traj_aligned = (scale * (traj_slam @ rot.T))

    # Compare directly
    # return np.mean(np.linalg.norm(traj_aligned - np.array(traj_smpl), axis=1)**2)
    return np.mean(np.linalg.norm(traj_aligned - np.array(traj_smpl), axis=1)**2)

def objective_huber(params, traj_slam: np.ndarray, traj_smpl: np.ndarray, delta: float = 1.0) -> float:
    scale = params[0]
    rotvec = params[1:4]

    # Optionally align both trajectories to the origin
    traj_smpl = traj_smpl - traj_smpl[0, :]
    traj_slam = traj_slam - traj_slam[0, :]

    # Compute rotation matrix from rotation vector
    rot = R.from_rotvec(rotvec).as_matrix()
    traj_aligned = scale * (traj_slam @ rot.T)

    # Compute Huber loss
    diffs = traj_aligned - traj_smpl
    residuals = np.linalg.norm(diffs, axis=1)
    loss = np.where(residuals <= delta,
                    0.5 * residuals**2,
                    delta * (residuals - 0.5 * delta))
    return np.mean(loss)


def objective_frame(params, traj_slam: np.ndarray, traj_smpl: np.ndarray) -> float:
    scale = params[0]
    rotvec = params[1:4]
    rot = R.from_rotvec(rotvec).as_matrix()

    # Align both trajectories to start at origin
    traj_smpl = traj_smpl - traj_smpl[0, :]
    traj_slam = traj_slam - traj_slam[0, :]

    # Apply transform to SLAM
    traj_slam_transformed = scale * (traj_slam @ rot.T)

    # Compute per-frame scale ratios
    slam_deltas = traj_slam_transformed[1:] - traj_slam_transformed[:-1]
    smpl_deltas = traj_smpl[1:] - traj_smpl[:-1]

    slam_norms = np.linalg.norm(slam_deltas, axis=1) + 1e-8
    smpl_norms = np.linalg.norm(smpl_deltas, axis=1) + 1e-8

    scale_ratios = slam_norms / smpl_norms
    return np.mean((scale_ratios - 1.0)**2)  # Minimize deviation from 1.0



def extract_number(s):
    match = re.search(r"\d+", s)
    return int(match.group()) if match else -1

def optimize_transform(slam_chunk: np.ndarray, smpl_chunk: np.ndarray) -> Tuple[float, np.ndarray, float]:
    if slam_chunk.shape != smpl_chunk.shape:
        return None, None, None, np.inf

    # init_params = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    init_params = np.array([1.0, 0.0, 0.0, 0.0])
    result = minimize(
        # objective,
        objective_frame,
        # objective_huber,
        init_params,
        args=(slam_chunk, smpl_chunk),
        method='L-BFGS-B',
        bounds=[(0.01, 10.0)] + [(-np.pi, np.pi)] * 3)
        # + [(-10.0, 10.0)] * 3)

    if not result.success:
        return None, None, None, np.inf

    scale = result.x[0]
    rotvec = result.x[1:4]
    # trans = result.x[4:7]
    # return scale, rotvec, trans, result.fun
    return scale, rotvec, result.fun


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
            scale, rotvec, error = optimize_transform(slam_seg, smpl_seg)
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

def  plot_rots(slam_rot):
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
    return scale * rot.apply(traj)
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



    
    


def main(args):
    # slam_gt = np.load(args.slam_gt_path, allow_pickle=True)
    # transl_gt = slam_gt["trans"][:2000:3]

    smpl_gt = Path(args.smpl_gt_dir)
    smpl_gt_files = sorted(
        [f for f in smpl_gt.rglob("fixed*.npz") if f.is_file()],
        key=lambda f: (
            f.parts[-4],  # person name (e.g., person001)
            f.parts[-3],  # sequence (e.g., seq1)
            extract_number(f.parts[-2]),  # segment (e.g., seg1)
            f.name        # file name (optional, if you want to sort within segment)
            )
        )
    smpl_gt_files = [np.load(f, allow_pickle=True) for f in smpl_gt_files]
    combined_gt_trans, combined_gt_quat = combine_rot_aa_and_trans(smpl_gt_files)
    # import ipdb; ipdb.set_trace()
    smpl_gt_files = [chunk["trans"] for chunk in smpl_gt_files]


    # Simulated input (replace these with your real data)
    slam_output = np.load(args.slam_output_path)
    slam_rot = slam_output["orientations_quat_wxyz"]

    # 2. Convert from wxyz to xyzw for scipy
    slam_rot = np.concatenate([slam_rot[:, 1:], slam_rot[:, 0:1]], axis=1)

    # 3. Construct Rotation objects
    slam_rot = R.from_quat(slam_rot)

    slam_traj = slam_output["positions_xyz"]


    T_slam_to_smpl = np.array([
        [ -1,  0,  0],   # X stays X
        [ 0,  0,  -1],   # Z becomes Y
        [ 0, 1,  0]    # -Y becomes Z
    ])
    slam_traj = slam_traj @ T_slam_to_smpl.T  # Apply transformation

    rot = R.from_matrix(T_slam_to_smpl)
    # axis_angle = rot.as_rotvec()  # This is the axis * angle (in radians)

    slam_rot = rot * slam_rot
    # slam_traj = slam_traj[:, [0, 2, 1]] * [1, 1, -1]  # Flip the y and z axes

    quat_wxyz = np.array(slam_output["orientations_quat_wxyz"][0])
    quat_xyzw = np.concatenate([quat_wxyz[1:], quat_wxyz[:1]])
    R_obj = R.from_quat(quat_xyzw)
    # print(np.linalg.det(R_obj.as_matrix()))
    if np.linalg.det(R_obj.as_matrix()) < 0:
        print("Warning: reflection detected")

    # Let's say you have 10 SMPL chunks each of length 50
    # smpl_chunks = [np.load(f"smpl_chunk_{i}.npy") for i in range(10)]  # each (50, 3)
    smpl_chunks = Path(args.smpl_chunks_dir)
    smpl_files = sorted(
        [f for f in smpl_chunks.rglob("*.npz") if f.is_file()],
        key=lambda f: (
            f.parts[-4],  # person name (e.g., person001)
            f.parts[-3],  # sequence (e.g., seq1)
            extract_number(f.parts[-2]),  # segment (e.g., seg1)
            f.name        # file name (optional, if you want to sort within segment)
        )
    )

    smpl_chunks = [np.load(f, allow_pickle=True) for f in smpl_files]
    # import ipdb; ipdb.set_trace()

    smpl_chunks = [chunk["translation"] for chunk in smpl_chunks]
    smpl_chunks = [align_smpl_to_ground(chunk)[0] for chunk in smpl_chunks]

    # If chunk 0 starts at index 0, chunk 1 starts at 50, etc.:
    chunk_start_indices = [i * 50 for i in range(len(smpl_chunks))]

    segment_size = 50
    overlap = 20
    error_thresh = 0.1

    slam_traj, slam_rot = align_smpl_to_ground(slam_traj, slam_rot)

    scale, rot = estimate_transform_from_smpl_chunks(
        slam_traj=slam_traj,
        smpl_chunks=smpl_chunks,
        chunk_start_indices=chunk_start_indices,
        segment_size=segment_size,
        overlap=overlap,
        error_thresh=error_thresh
    )

    aligned_slam = apply_transform(slam_traj, scale, rot)
    aligned_slam = aligned_slam + np.array(smpl_chunks[0][0, :])  # Align to origin
    # print("Estimated Scale:", scale)

    # aligned_slam, slam_rot = align_smpl_to_ground(aligned_slam, slam_rot)
    # slam_rot = slam_rot.as_rotvec()


    import matplotlib.pyplot as plt
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    # ax.plot(*slam_traj.T, label="Original SLAM")
    ax.plot(*aligned_slam.T, label="Aligned SLAM")
    # ax.plot(*transl_gt.T, label="GT SLAM")
    ax.plot(*np.concatenate(smpl_gt_files[:13]).T, label="SMPL GT 5 sec (all chunks)")
    ax.plot(*np.concatenate(smpl_chunks[:13]).T, label="SMPL (all chunks)", alpha=0.5)
    # Add axis labels
    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_zlabel('Z axis')
    ax.legend()
    plt.show()

    slam_rot_quat = slam_rot.as_quat()
    slam_rot_quat = np.concatenate([slam_rot_quat[:, 3:4], slam_rot_quat[:, :3]], axis=1)  # (w, x, y, z)
    # plot_rots(slam_rot)
    ate = get_ate(combined_gt_trans, combined_gt_quat, aligned_slam, slam_rot_quat)

    slam_rot = rot * slam_rot
    slam_rot = slam_rot.as_rotvec()
    aligned_slam = torch.Tensor(aligned_slam)


    # save reconstructions
    start_idx, file_idx = 0, 0
    smpl_length = 50
    slam_aligned_smpl = [np.load(f, allow_pickle=True) for f in smpl_files]
    while not start_idx + 50 > aligned_slam.shape[0]:
        # import ipdb; ipdb.set_trace()
        data = dict(slam_aligned_smpl[file_idx])
        # print(data)
        data["translation"] = aligned_slam[start_idx:start_idx+smpl_length].cpu().numpy().astype(np.float32)
        data["root_ori_aa"] = slam_rot[start_idx:start_idx+smpl_length].astype(np.float32)
        start_idx += smpl_length

        # Get partial path (keep last 3 directories and filename)
        tail_path = Path(*smpl_files[file_idx].parts[-4:])  # Get last 4 parts: 3 dirs + filename
        save_path = Path(args.save_path_prefix) / tail_path

        # Make sure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Save updated file
        np.savez(save_path, **data)
        file_idx += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slam_gt_path", type=str, required=False, help="Path to SLAM ground truth .npz", 
                        default="")
    parser.add_argument("--slam_output_path", type=str, required=True, help="Path to predicted SLAM .npz",
                         default="reconstructions/experiments/egosimreal/subject001/s1/Pelvis_anonymized_2k/pred_Pelvis.npz")
    parser.add_argument("--smpl_gt_dir", type=str, required=True, help="Root directory of SMPL GT files",
                         default="gt_path")
    parser.add_argument("--smpl_chunks_dir", type=str, required=True, help="Root directory of SMPL chunks", 
                        default="labelled_test_data_path")
    parser.add_argument("--save_path_prefix", type=str, required=True, help="Root directory of SMPL chunks", 
                        default="reconstructions/align_to_smpl")
    

    args = parser.parse_args()

    main(args)