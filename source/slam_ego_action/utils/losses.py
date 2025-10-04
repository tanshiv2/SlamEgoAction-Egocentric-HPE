import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from typing import Callable, Dict, Any
from slam_ego_action.utils.vis import plot_traj, plot_rot


def objective_frame(params: np.ndarray, smpl_traj: np.ndarray, slam_traj: np.ndarray, weights: Dict[str, float]) -> float:
    """Objective function using frame-wise distance."""
    scale = params[0]
    rot_quat_xyzw = params[1:5]
    rot = R.from_quat(rot_quat_xyzw)

    transformed_traj = scale * rot.apply(slam_traj)
    distances = np.linalg.norm(transformed_traj - smpl_traj, axis=1)
    return np.mean(distances)


def objective(params, slam_traj: np.ndarray, smpl_traj: np.ndarray) -> float:
    # import ipdb; ipdb.set_trace()
    scale = params[0]
    rotvec = params[1:4]
    # trans = params[4:7]
    # traj_aligned = transform_traj(traj_slam, scale, rotvec, trans)
    smpl_traj = smpl_traj -  smpl_traj[0, :]  # Align SMPL to origin
    slam_traj = slam_traj - slam_traj[0, :]  # Align SLAM to origin

    # diff_slam = np.linalg.norm(np.diff(traj_aligned, axis=0), axis=1)
    # diff_smpl = np.linalg.norm(np.diff(traj_smpl, axis=0), axis=1)
    # difference = np.mean((diff_slam - diff_smpl)**2)
    # print(difference)

    rot = R.from_rotvec(rotvec).as_matrix()
    traj_aligned = (scale * (slam_traj @ rot.T))

    # Compare directly
    # return np.mean(np.linalg.norm(traj_aligned - np.array(traj_smpl), axis=1)**2)
    return np.mean(np.linalg.norm(traj_aligned - np.array(smpl_traj), axis=1)**2)


def shuffle_trajectories(slam_trajs, smpl_trajs, smpl_rots, slam_rots):
    import random

    # Bundle all trajectories together as tuples
    paired_data = list(zip(slam_trajs, smpl_trajs, smpl_rots, slam_rots))

    # Shuffle the paired list
    random.shuffle(paired_data)

    # Unzip them back into separate lists (preserving index alignment)
    slam_trajs, smpl_trajs, smpl_rots, slam_rots = zip(*paired_data)

    # Convert back to lists (if needed)
    slam_trajs = list(slam_trajs)
    smpl_trajs = list(smpl_trajs)
    smpl_rots = list(smpl_rots)
    slam_rots = list(slam_rots)

    return slam_trajs, smpl_trajs, smpl_rots, slam_rots


def objective_global(params, slam_trajs, smpl_trajs, smpl_rots, slam_rots, R_offset, t_offset):
    scale = params[0]
    rotvec = params[1:4]
    rot = R.from_rotvec(rotvec).as_matrix()

    total_loss = 0.0
    N = len(slam_trajs)
    # import ipdb; ipdb.set_trace()
    # print(N)
    slam_trajs, smpl_trajs, smpl_rots, slam_rots = shuffle_trajectories(slam_trajs, smpl_trajs, smpl_rots, slam_rots)

    # Step 1: Compute all weights first
    weights = [
        (trajectory_weight(slam_trajs[i], smpl_trajs[i]), i)
        for i in range(len(slam_trajs))
    ]


    top_20 = int(N*0.8)
    # Step 2: Sort and take top 10 weights
    top_indices = [i for (_, i) in sorted(weights, reverse=True)[:top_20]]

    skip_count = 0

    # for i in range(N):
    for i in top_indices:
        slam_traj = slam_trajs[i]    # shape (T, 3)
        smpl_traj = smpl_trajs[i]    # shape (T, 3)
        slam_rot = slam_rots[i]      # shape (T, 3)
        smpl_rot = smpl_rots[i]      # shape (T, 3)

        seq_idx = i / float(top_20)
        decay_weight = np.exp(-0.3 * seq_idx)
        # print(decay_weight)
        # import ipdb; ipdb.set_trace()


        smpl_motion = np.linalg.norm(np.diff(smpl_traj, axis=0), axis=1)
        slam_motion = np.linalg.norm(np.diff(slam_traj, axis=0), axis=1)
        
        median_slam = np.median(slam_motion)
        mad_slam = np.median(np.abs(slam_motion - median_slam))

        median_smpl = np.median(smpl_motion)
        mad_smpl = np.median(np.abs(smpl_motion - median_smpl))

        # Define a robust spike threshold (commonly: 3 × MAD)
        if np.any(np.abs(slam_motion - median_slam) > 3 * mad_slam) or np.any(np.abs(smpl_motion - median_smpl) > 3 * mad_smpl) :
            skip_count += 1
            continue

        weight = trajectory_weight(slam_trajs[i], smpl_trajs[i])
        loss = compute_single_traj_loss(
            scale, rot, slam_traj, smpl_traj, smpl_rot, slam_rot, R_offset, t_offset
        )
        total_loss += weight * abs(loss)

    print(total_loss)
    # return total_loss / N
    return total_loss / top_20


def compute_single_traj_loss(scale, rot, slam_traj, smpl_traj, smpl_rot, slam_rot, R_offset, t_offset):
    slam_rot = R_offset * R.from_rotvec(slam_rot)
    slam_rot = slam_rot.as_rotvec()

    vertex_poses = smpl_rot.shape[0]

    rotations, translations = np.zeros((vertex_poses, 3)), np.zeros((vertex_poses, 3))
    # Apply global coord transform and scale
    traj_aligned = (scale * (rot @ slam_traj.T).T)

    for i in range(vertex_poses):
        # SLAM frame's orientation and translation at time i
        R_Vi = R.from_rotvec(slam_rot[i]).as_matrix()
        t_Vi = traj_aligned[i]

        # At frame 0, establish the "virtual sensor" offset
        if i == 0:
            # R_O0 = R.from_rotvec(smpl_rot[0]).as_matrix()
            R_V0 = R.from_rotvec(slam_rot[0]).as_matrix()
            t_O0 = traj_aligned[0]
            t_V0 = R_V0 @ t_offset + t_O0

            offset = t_V0 - t_Vi
            traj_aligned += offset  # align SLAM to virtual sensor
            t_Vi = traj_aligned[i]

        # For every frame, infer pelvis from sensor pose
        # This is the *direct* transform: invert local lever arm transform
        # R_Vi_fixed = R_Vi @ R_delta_inv
        t_Oi = t_Vi - R_Vi @ t_offset
        R_Oi = R_Vi # Assume sensor and pelvis aligned in rotation

        rotations[i] = R.from_matrix(R_Oi).as_rotvec()
        translations[i] = t_Oi

    # Align start points
    # offset = smpl_traj[0] - slam_to_smpl[0]
    # traj_aligned_ = offset + slam_to_smpl

    # --- Normalization Factors ---
    traj_scale = np.mean(np.linalg.norm(translations - translations[0], axis=1)) + 1e-6
    vel_scale = np.mean(np.linalg.norm(np.diff(translations, axis=0), axis=1)) + 1e-6

    # --- Losses ---
    pos_error = np.linalg.norm(translations - smpl_traj, axis=1)
    vel_error = np.linalg.norm(np.diff(translations, axis=0) - np.diff(smpl_traj, axis=0), axis=1)

    pos_loss = np.mean(huber(pos_error)) / traj_scale
    vel_loss = np.mean(huber(vel_error)) / vel_scale
    
    
    total_loss = pos_loss + 0.2 * vel_loss
    return total_loss

# def compute_single_traj_loss(scale, rot, slam_traj, smpl_traj, smpl_rot, slam_rot, R_offset, t_offset):
#     # slam_rot = R_offset * R.from_rotvec(slam_rot)
#     # slam_rot = slam_rot.as_rotvec()
#     # slam_rot = slam_rot.as_rotvec()

#     vertex_poses = smpl_rot.shape[0]

#     rotations, translations = np.zeros((vertex_poses, 3)), np.zeros((vertex_poses, 3))
#     # Apply global coord transform and scale
#     traj_aligned = (scale * (rot @ slam_traj.T).T)
#     offset = smpl_traj[0] - traj_aligned[0]
#     traj_aligned += offset
#     translations = traj_aligned

#     # --- Normalization Factors ---
#     traj_scale = np.mean(np.linalg.norm(translations - translations[0], axis=1)) + 1e-6
#     vel_scale = np.mean(np.linalg.norm(np.diff(translations, axis=0), axis=1)) + 1e-6

#     # --- Losses ---
#     pos_error = np.linalg.norm(translations - smpl_traj, axis=1)
#     vel_error = np.linalg.norm(np.diff(translations, axis=0) - np.diff(smpl_traj, axis=0), axis=1)

#     pos_loss = np.mean(huber(pos_error)) / traj_scale
#     vel_loss = np.mean(huber(vel_error)) / vel_scale
    
    
#     total_loss = pos_loss + 0.2 * vel_loss
#     return total_loss


def trajectory_weight(slam_traj, smpl_traj):
    # Heuristic: larger motion = more informative
    # motion_range = np.linalg.norm(smpl_traj[-1] - smpl_traj[0])
    motion_range = np.mean(np.linalg.norm(smpl_traj - np.mean(smpl_traj, axis=0), axis=1))
    return np.clip(motion_range, 1e-2, 10)


def huber(x, delta=1.0):
    abs_x = np.abs(x)
    return np.where(abs_x <= delta, 0.5 * x**2, delta * (abs_x - 0.5 * delta))


def objective_robust_(params, slam_traj: np.ndarray, smpl_traj: np.ndarray, smpl_rot, slam_rot, R_offset, t_offset) -> float:
    # import ipdb; ipdb.set_trace()
    scale = params[0]
    rotvec = params[1:4]
    rot = R.from_rotvec(rotvec).as_matrix()


    slam_rot = R_offset * R.from_rotvec(slam_rot)
    slam_rot = slam_rot.as_rotvec()

    vertex_poses = smpl_rot.shape[0]

    rotations, translations = np.zeros((vertex_poses, 3)), np.zeros((vertex_poses, 3))
    # Apply global coord transform and scale
    traj_aligned = (scale * (rot @ slam_traj.T).T)

    for i in range(vertex_poses):
        # SLAM frame's orientation and translation at time i
        R_Vi = R.from_rotvec(slam_rot[i]).as_matrix()
        t_Vi = traj_aligned[i]

        # At frame 0, establish the "virtual sensor" offset
        if i == 0:
            # R_O0 = R.from_rotvec(smpl_rot[0]).as_matrix()
            R_V0 = R.from_rotvec(slam_rot[0]).as_matrix()
            t_O0 = traj_aligned[0]
            t_V0 = R_V0 @ t_offset + t_O0

            offset = t_V0 - t_Vi
            traj_aligned += offset  # align SLAM to virtual sensor
            t_Vi = traj_aligned[i]

        # For every frame, infer pelvis from sensor pose
        # This is the *direct* transform: invert local lever arm transform
        # R_Vi_fixed = R_Vi @ R_delta_inv
        t_Oi = t_Vi - R_Vi @ t_offset
        R_Oi = R_Vi # Assume sensor and pelvis aligned in rotation

        rotations[i] = R.from_matrix(R_Oi).as_rotvec()
        translations[i] = t_Oi

    # Align start points
    # offset = smpl_traj[0] - slam_to_smpl[0]
    # traj_aligned_ = offset + slam_to_smpl

    # --- Normalization Factors ---
    traj_scale = np.mean(np.linalg.norm(translations - translations[0], axis=1)) + 1e-6
    vel_scale = np.mean(np.linalg.norm(np.diff(translations, axis=0), axis=1)) + 1e-6

    # --- Losses ---
    pos_loss = np.mean(np.linalg.norm(translations - smpl_traj, axis=1)**2) / traj_scale
    vel_slam = np.diff(translations, axis=0)
    vel_smpl = np.diff(smpl_traj, axis=0)
    vel_loss = np.mean(np.linalg.norm(vel_slam - vel_smpl, axis=1)**2) / vel_scale

    total_loss = pos_loss + 0.2 * vel_loss
    return total_loss

def objective_robust(params, slam_traj: np.ndarray, smpl_traj: np.ndarray, smpl_rot, t_offset) -> float:
    # import ipdb; ipdb.set_trace()
    scale = params[0]
    yaw_angle = params[1]
    rot = R.from_euler('z', yaw_angle).as_matrix()
    # rot = R.from_rotvec(rotvec).as_matrix()

    # import ipdb; ipdb.set_trace()

    # trans = params[4:7]
    # traj_aligned = transform_traj(traj_slam, scale, rotvec, trans)
    # smpl_traj = smpl_traj -  smpl_traj[0, :]  # Align SMPL to origin
    # slam_traj = slam_traj - slam_traj[0, :]  # Align SLAM to origin
    smpl_rot = R.from_rotvec(smpl_rot)

    slam_to_smpl = slam_traj - smpl_rot.apply(t_offset)
    # offset = smpl_traj[0] - slam_to_smpl[0]
    # traj_aligned_ = offset + slam_to_smpl

    # diff_slam = np.linalg.norm(np.diff(traj_aligned, axis=0), axis=1)
    # diff_smpl = np.linalg.norm(np.diff(traj_smpl, axis=0), axis=1)
    # difference = np.mean((diff_slam - diff_smpl)**2)
    # print(difference)

    traj_aligned = (scale * (rot @ slam_to_smpl.T).T)
    # Main loss: L2 alignment to SMPL trajectory
    pos_loss = np.mean(np.linalg.norm(traj_aligned - smpl_traj, axis=1)**2)
    traj_scale = np.linalg.norm(smpl_traj[-1] - smpl_traj[0]) + 1e-6
    pos_loss = pos_loss / traj_scale
    

    vel_slam = np.diff(traj_aligned, axis=0)
    vel_smpl = np.diff(smpl_traj, axis=0)
    vel_loss = np.mean(np.linalg.norm(vel_slam - vel_smpl, axis=1)**2)

    vel_scale = np.mean(np.linalg.norm(vel_smpl, axis=1)) + 1e-6
    vel_loss /= vel_scale

    # Compare directly
    # return np.mean(np.linalg.norm(traj_aligned - np.array(traj_smpl), axis=1)**2)
    return pos_loss + 0.2 * vel_loss


def objective_huber(params: np.ndarray, smpl_traj: np.ndarray, slam_traj: np.ndarray) -> float:
    """Objective function using Huber loss."""
    delta = 0.5
    scale = params[0]
    rot_quat_xyzw = params[1:5]
    rot = R.from_quat(rot_quat_xyzw)

    transformed_traj = scale * rot.apply(slam_traj)
    errors = np.linalg.norm(transformed_traj - smpl_traj, axis=1)
    huber_loss = np.where(errors < delta, 0.5 * errors ** 2, delta * (errors - 0.5 * delta))
    return np.mean(huber_loss)


def get_objective_function(method: str = None) -> Callable:
    """Returns the objective function based on the given method."""
    if method == 'frame':
        return objective_frame
    elif method == 'huber':
        return objective_huber
    elif method == 'better':
        return objective_robust
    elif method == 'all_rots':
        return objective_robust_
    elif method == 'global':
        return objective_global
    elif method == None:
        return objective
    else:
        raise ValueError(f"Unknown optimization method: {method}")

