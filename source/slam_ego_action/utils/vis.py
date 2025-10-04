import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Not needed in modern matplotlib, but kept for older versions
from scipy.spatial.transform import Rotation as R
import torch

def plot_traj(positions, title):
    # import ipdb; ipdb.set_trace()

    # try:
    #     positions = traj["positions_xyz"]
    # except KeyError as e:
    #     positions = traj["translation"]


    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Plotting the trajectory
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], label='Trajectory', color='blue')

    # Add axis labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend()
    # plt.show()

    plt.savefig(f"logs/lever_arm/{title}.png")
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

    plt.savefig(f"logs/overlap_{title}.png")
    plt.show()
    plt.close()


# def plot_traj_2_time(positions, positions_2, title):
#     # import ipdb; ipdb.set_trace()

#     # try:
#     #     positions = traj["positions_xyz"]
#     # except KeyError as e:
#     #     positions = traj["translation"]


#     fig = plt.figure()
#     ax = fig.add_subplot(111, projection='3d')

#     # Plotting the trajectory
#     ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], label='Trajectory', color='blue', linewidth=0.5)
#     ax.plot(positions_2[:, 0], positions_2[:, 1], positions_2[:, 2], label='Trajectory', color='red', linewidth=0.5)
#     # Draw arrows every nth frame for clarity (e.g., every 5th)
#     for i in range(0, min(len(positions), len(positions_2)), 1):
#         p1 = positions[i]
#         p2 = positions_2[i]
#         arrow_vec = p2 - p1
#         ax.quiver(
#             p1[0], p1[1], p1[2],
#             arrow_vec[0], arrow_vec[1], arrow_vec[2],
#             color='black', linewidth=0.6, arrow_length_ratio=0.1, alpha=0.8
#         )
#     ax.scatter(positions[0][0], positions[0][1], positions[0][2], color='blue', s=10, label='start')
#     # from matplotlib import cm
#     # from matplotlib.colors import Normalize

#     # norm = Normalize(vmin=0, vmax=len(positions))
#     # cmap1 = cm.Blues
#     # cmap2 = cm.Reds

#     # for i in range(len(positions)-1):
#     #     ax.plot(
#     #         positions[i:i+2, 0],
#     #         positions[i:i+2, 1],
#     #         positions[i:i+2, 2],
#     #         color=cmap1(norm(i)), linewidth=1
#     #     )
#     #     ax.plot(
#     #         positions_2[i:i+2, 0],
#     #         positions_2[i:i+2, 1],
#     #         positions_2[i:i+2, 2],
#     #         color=cmap2(norm(i)), linewidth=1
#     #     )


#     # Add axis labels
#     ax.set_xlabel('X')
#     ax.set_ylabel('Y')
#     ax.set_zlabel('Z')
#     ax.set_title(title)
#     ax.legend()
#     set_axes_equal(ax)

#     plt.savefig(f"logs/overlap_{title}.png")
#     plt.show()
#     plt.close()


def plot_traj_2_time(positions, positions_2, title):
    fig, ax = plt.subplots(figsize=(6, 6))

    # Plot 2D trajectories (X vs Y)
    ax.plot(positions[:, 0], positions[:, 1], label='t_slam', color='blue', linewidth=0.5)
    ax.plot(positions_2[:, 0], positions_2[:, 1], label='t_opt', color='red', linewidth=0.5)

    # Arrows showing per-frame differences
    for i in range(0, min(len(positions), len(positions_2)), 1):
        p1 = positions[i][:2]     # Only take X, Y
        p2 = positions_2[i][:2]
        arrow_vec = p2 - p1
        ax.arrow(
            p1[0], p1[1],
            arrow_vec[0], arrow_vec[1],
            color='black', alpha=0.5,
            head_width=0.02, head_length=0.02, linewidth=0.5, length_includes_head=True
        )

    # Start marker
    ax.scatter(positions[0][0], positions[0][1], color='blue', s=10, label='Start')

    # Labels and layout
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(title)
    ax.axis('equal')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(f"logs/overlap_{title}_2d.png")
    plt.show()
    plt.close()


def plot_rot(global_rot):

    # Original coordinate axes
    origin = np.zeros((3,))
    axes = np.eye(3)  # x, y, z unit vectors

    # Apply global rotation to the axes
    rotated_axes = global_rot.apply(axes)

    # Plot
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    colors = ['r', 'g', 'b']
    labels = ['X', 'Y', 'Z']

    for i in range(3):
        ax.quiver(*origin, *rotated_axes[i], color=colors[i], label=f'Rotated {labels[i]}-axis')
        ax.quiver(*origin, *axes[i], color=colors[i], linestyle='dashed', alpha=0.3, label=f'Original {labels[i]}-axis')

    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    plt.title('Global Rotation Visualization')
    # plt.show()


# def plot_rotation(root_orient, slam_orient, slam_trans=None):
#     import numpy as np

#     # Step 1: Compute mean direction of motion
#     rot_mats = R.from_rotvec(root_orient).as_matrix()  # (T, 3, 3)

#     vel = np.diff(slam_trans, axis=0)          # (T-1, 3)
#     mean_dir = np.mean(vel, axis=0)            # (3,)
#     mean_dir = mean_dir / np.linalg.norm(mean_dir)  # normalize

#     # R_align = rot_mats.T   # Transpose == inverse if R is a rotation matrix

#     # Rotate SLAM trajectory
#     # aligned_traj = (rot_mats @ slam_trans.T).T

#     smpl_forward = rot_mats @ np.array([0, 1, 0])  # Global forward direction of body at frame 0
#     smpl_forward = smpl_forward / np.linalg.norm(smpl_forward)

#     # Axis to rotate around = cross product
#     axis = np.cross(mean_dir, rot_mats)
#     axis_norm = np.linalg.norm(axis)

#     if axis_norm < 1e-6:
#         R_align = R.identity()
#     else:
#         axis = axis / axis_norm
#         angle = np.arccos(np.clip(np.dot(mean_dir, rot_mats), -1.0, 1.0))
#         R_align = R.from_rotvec(axis * angle)

#     aligned_traj = R_align.apply(slam_trans)

#     # Optionally keep starting point the same
#     aligned_traj -= aligned_traj[0] - slam_trans[0]


#     fig = plt.figure()
#     ax = fig.add_subplot(111, projection='3d')

#     ax.plot(aligned_traj[:, 0], aligned_traj[:, 1], aligned_traj[:, 2], label='aligned Trajectory', color='blue', linewidth=2)

#     ax.plot(slam_trans[:, 0], slam_trans[:, 1], slam_trans[:, 2], label='slam Trajectory', color='black', linewidth=2)

#     ax.set_xlabel("X")
#     ax.set_ylabel("Y")
#     ax.set_zlabel("Z")

#     plt.show()


from scipy.spatial.transform import Rotation as R
import numpy as np
import matplotlib.pyplot as plt

def plot_rotation(root_orient, slam_orient, slam_trans=None, smpl_trans=None):
    # Convert a single rotation vector to matrix (3, 3)
    rot_mat = R.from_rotvec(root_orient).as_matrix()
    # slam_orient = np.concatenate([slam_orient[1:], slam_orient[:1]])
    # slam_rot_mat = R.from_quat(slam_orient).as_matrix()
    if slam_orient.shape[-1] == 4:
        slam_orient = slam_orient[[1, 2, 3, 0]]
        slam_orient = R.from_quat(slam_orient).as_rotvec()

    # import ipdb; ipdb.set_trace()

    slam_rot_mat = R.from_rotvec(slam_orient).as_matrix()

    origin = np.array([0, 0, 0])
    x_axis = rot_mat @ np.array([1, 0, 0])  # Red
    y_axis = rot_mat @ np.array([0, 1, 0])  # Green
    z_axis = rot_mat @ np.array([0, 0, 1])  # Blue

    dd_x_axis = slam_rot_mat @ np.array([1, 0, 0])  # Red
    dd_y_axis = slam_rot_mat @ np.array([0, 1, 0])  # Green
    dd_z_axis = slam_rot_mat @ np.array([0, 0, 1])  # Blue

    # slam_rot = R.from_quat(slam_orient)  # shape (T,)
    # slam_trans_world = (slam_rot_mat @ slam_trans.T).T

    # # Compute SMPL's forward direction (Y axis assumed to be facing)
    # smpl_forward = rot_mat @ np.array([0, 1, 0])
    # smpl_forward = smpl_forward / np.linalg.norm(smpl_forward)

    # # Compute SLAM motion direction (mean of velocity vectors)
    # vel = np.diff(slam_trans, axis=0)
    # mean_dir = np.mean(vel, axis=0)
    # mean_dir = mean_dir / np.linalg.norm(mean_dir)

    # # Compute rotation to align SLAM direction to SMPL forward
    # axis = np.cross(mean_dir, smpl_forward)
    # axis_norm = np.linalg.norm(axis)

    # if axis_norm < 1e-6:
    #     R_align = R.identity()
    # else:
    #     axis = axis / axis_norm
    #     angle = np.arccos(np.clip(np.dot(mean_dir, smpl_forward), -1.0, 1.0))
    #     R_align = R.from_rotvec(axis * angle)

    # # Apply alignment rotation to SLAM trajectory
    # aligned_traj = R_align.apply(slam_trans)
    # aligned_traj -= aligned_traj[0] - slam_trans[0]  # Optional: keep same start point


    # Plotting
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    # ax.plot(aligned_traj[:, 0], aligned_traj[:, 1], aligned_traj[:, 2], label='aligned SLAM', color='blue')
    ax.plot(slam_trans[:, 0], slam_trans[:, 1], slam_trans[:, 2], label='Full SLAM', color='black')
    ax.plot(smpl_trans[:, 0], smpl_trans[:, 1], smpl_trans[:, 2], label='EgoSim segment', color='gray')


    # ax.plot(slam_trans_world[:, 0], slam_trans_world[:, 1], slam_trans_world[:, 2], label='original SLAM', color='black')


    # Plot SMPL rotation axes
    ax.quiver(*origin, *x_axis, color='r', linestyle='--',label='SMPL X', length=1.0)
    ax.quiver(*origin, *y_axis, color='g', linestyle='--', label='SMPL Y', length=1.0)
    ax.quiver(*origin, *z_axis, color='b', linestyle='--', label='SMPL Z ', length=1.0)

    ax.quiver(*slam_trans[0], *dd_x_axis, color='r', label='SLAM X', length=1.0)
    ax.quiver(*slam_trans[0], *dd_y_axis, color='g', label='SLAM Y', length=1.0)
    ax.quiver(*slam_trans[0], *dd_z_axis, color='b', label='SLAM Z', length=1.0)

    set_axes_equal(ax)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()
    plt.show()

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




def plot_rotvecs(rotvecs, title="Rotation Vectors"):
    """
    rotvecs: np.ndarray of shape (T, 3) - rotation vectors
    """
    T = rotvecs.shape[0]
    fig, ax = plt.subplots(3, 1, figsize=(12, 6), sharex=True)

    labels = ['X', 'Y', 'Z']
    for i in range(3):
        ax[i].plot(range(T), rotvecs[:, i], label=f'{labels[i]}', color=['r', 'g', 'b'][i])
        ax[i].legend()
        ax[i].set_ylabel(f'RotVec {labels[i]} (rad)')

    ax[2].set_xlabel('Frame Index')
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()









def plot_yaw(root_orient, slam_orient, slam_trans=None):
    # root_orient_smpl: shape (T,4) quats in [x,y,z,w]
    # r0 = R.from_quat(root_orient_smpl[0])       # SMPL root at frame 0
    # # Convert to euler (“zyx” gives [yaw, pitch, roll])
    # yaw_smpl = r0.as_euler('zyx', degrees=False)[0]

    # import ipdb; ipdb.set_trace()



    # Example: assuming smpl_rotvecs is (T, 3)
    rot_mats = R.from_rotvec(root_orient).as_matrix()  # (T, 3, 3)


    # Assume SMPL faces along +Z axis in its local frame
    facing_dirs = rot_mats @ np.array([0, 0, 1])  # (T, 3)
    yaw_smpl = np.arctan2(facing_dirs[1], facing_dirs[0])  # in radians

    euler = R.from_matrix(rot_mats).as_euler('xyz', degrees=False)
    pitch = euler[1]  # This is rotation about Y
    print(pitch)


    # slam_traj: shape (T,3)
    # slam_trans = torch.diff(slam_trans).mean()
    # delta = slam_trans[1] - slam_trans[0]         # first step vector
    # yaw_slam = np.arctan2(delta[1], delta[0])   # atan2(dy, dx)

    if isinstance(slam_trans, torch.Tensor):
        pts = slam_trans.cpu().numpy()
    else:
        pts = slam_trans

    # compute frame-to-frame vectors
    deltas = np.diff(pts, axis=0)                # shape (T-1, 3)
    mean_delta = deltas.mean(axis=0)             # shape (3,)
    # import ipdb; ipdb.set_trace()

    yaw_slam = np.arctan2(mean_delta[1], mean_delta[0])
    yaw_diff = yaw_smpl - yaw_slam
    R_align  = R.from_euler('z', yaw_diff)      # pure yaw around Z

    aligned_traj = R_align.apply(slam_trans)

    aligned_traj -= (aligned_traj[0] - slam_trans[0])

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(aligned_traj[:, 0], aligned_traj[:, 1], aligned_traj[:, 2], label='aligned Trajectory', color='blue', linewidth=2)

    ax.plot(slam_trans[:, 0], slam_trans[:, 1], slam_trans[:, 2], label='slam Trajectory', color='black', linewidth=2)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    plt.show()


def plot_basis():
    import numpy as np
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title("SMPL World Coordinate Frame (Z-up)")

    # Origin
    origin = np.array([0, 0, 0])
    length = 0.5  # length of basis vectors

    # SMPL uses Z-up by default
    x_axis = origin + np.array([length, 0, 0])
    y_axis = origin + np.array([0, length, 0])
    z_axis = origin + np.array([0, 0, length])

    # Plot basis vectors
    ax.quiver(*origin, *(x_axis - origin), color='r', label='X (Right)')
    ax.quiver(*origin, *(y_axis - origin), color='g', label='Y (Forward)')
    ax.quiver(*origin, *(z_axis - origin), color='b', label='Z (Up)')

    # Format
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(0, 1)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.view_init(elev=30, azim=45)
    plt.tight_layout()
    plt.show()
    plt.close()




import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

def plot_root_orient(root_orient, smpl_trans, slam_orient, slam_trans=None):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    T = root_orient.shape[0]
    ax.plot(smpl_trans[:, 0], smpl_trans[:, 1], smpl_trans[:, 2],
            label='SMPL Trajectory', color='black', linewidth=2)

    rot_mats = R.from_rotvec(root_orient).as_matrix()  # (T, 3, 3)

    # Draw 3 local axes per SMPL frame
    for i in range(T):
        origin = smpl_trans[i]
        R_i = rot_mats[i]
        # Local axes
        x_dir, y_dir, z_dir = R_i[:, 0], R_i[:, 1], R_i[:, 2]
        ax.quiver(*origin, *x_dir, color='r', length=0.01, normalize=True)
        ax.quiver(*origin, *y_dir, color='g', length=0.01, normalize=True)
        ax.quiver(*origin, *z_dir, color='b', length=0.01, normalize=True)

    # SLAM trajectory
    if slam_trans is not None:
        ax.plot(slam_trans[:, 0], slam_trans[:, 1], slam_trans[:, 2],
                label='SLAM Trajectory', color='purple', linewidth=2)

    if slam_orient is not None:
        if slam_orient.shape[-1] == 4:
            slam_orient = slam_orient[:, [1, 2, 3, 0]]
            slam_orient = R.from_quat(slam_orient).as_rotvec()
        slam_rot_mats = R.from_rotvec(slam_orient).as_matrix()  # (T, 3, 3)
        
        for i in range(T):
            origin = slam_trans[i]
            R_i = slam_rot_mats[i]
            x_dir, y_dir, z_dir = R_i[:, 0], R_i[:, 1], R_i[:, 2]
            ax.quiver(*origin, *x_dir, color='r', length=0.01, normalize=True, alpha=0.5)
            ax.quiver(*origin, *y_dir, color='g', length=0.01, normalize=True, alpha=0.5)
            ax.quiver(*origin, *z_dir, color='b', length=0.01, normalize=True, alpha=0.5)

    ax.set_title("SMPL & SLAM Local Axes per Frame")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()
    plt.show()






# def plot_root_orient(root_orient, smpl_trans, slam_orient, slam_trans=None):

#     fig = plt.figure()
#     ax = fig.add_subplot(111, projection='3d')

#     # Origin for arrows
#     T = root_orient.shape[0]

#     ax.plot(smpl_trans[:, 0], smpl_trans[:, 1], smpl_trans[:, 2], label='SMPL Trajectory', color='black', linewidth=2)

#     # Example: assuming smpl_rotvecs is (T, 3)
#     rot_mats = R.from_rotvec(root_orient).as_matrix()  # (T, 3, 3)

#     # Assume SMPL faces along +Z axis in its local frame
#     # facing_dirs = rot_mats @ np.array([1, 1, 1])  # (T, 3)
#     facing_dirs = rot_mats @ np.array([0, 0, 1])  # (T, 3)

#     # Now plot these as arrows (like before)
#     ax.quiver(smpl_trans[:,0], smpl_trans[:,1], smpl_trans[:,2],
#             facing_dirs[:,0], facing_dirs[:,1], facing_dirs[:,2],
#           color='blue', length=0.1, normalize=True, label="SMPL Facing Direction")

#     # # Plot first set
#     # ax.quiver(trans[:,0], trans[:,1], trans[:,2],
#     #         rot1[:,0], rot1[:,1], rot1[:,2],
#     #         color='blue', length=0.1, normalize=False, label="Set 1")

#     ax.plot(slam_trans[:, 0], slam_trans[:, 1], slam_trans[:, 2], label='SLAM Trajectory', color='purple', linewidth=2)

#     if slam_orient.shape[-1] == 4:
#         slam_orient = slam_orient[:, [1, 2, 3, 0]]
#         slam_orient = R.from_quat(slam_orient).as_rotvec()

#     # Example: assuming smpl_rotvecs is (T, 3)
#     slam_rot_mats = R.from_rotvec(slam_orient).as_matrix()  # (T, 3, 3)

#     # Assume SMPL faces along +Z axis in its local frame
#     # slam_facing_dirs = slam_rot_mats @ np.array([1, 1, 1])  # (T, 3)
#     slam_facing_dirs = slam_rot_mats @ np.array([0, 0, 1])  # (T, 3)

#     if slam_orient is not None:
#         # Plot second set
#         ax.quiver(slam_trans[:,0], slam_trans[:,1], slam_trans[:,2],
#                 slam_facing_dirs[:,0], slam_facing_dirs[:,1], slam_facing_dirs[:,2],
#                 color='red', length=0.1, normalize=False, label="Set 2")

#     ax.set_title("3D Rotation Vectors")
#     ax.set_xlabel("X")
#     ax.set_ylabel("Y")
#     ax.set_zlabel("Z")
#     ax.legend()
#     plt.show()
    


def plot_lever_arm(smpl_trans, t_offset):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    origin = np.array([0, 0, 0])
    end = t_offset

    ax.quiver(smpl_trans[0], smpl_trans[1], smpl_trans[2],
              end[0], end[1], end[2],
              color='blue', length=1.0, normalize=True)

    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Lever Arm (t_offset) in SMPL Frame')

    plt.show()



def plot_rotation_frames_same_origin(R_Vi, R_Oi, R_delta_inv, origin=np.zeros(3), axis_len=0.2, margin=0.1):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    frames = [R_Vi, R_Oi, R_delta_inv]
    labels = ["SLAM (R_Vi)", "SMPL (R_Oi)", "DeltaInv (R_Δ⁻¹)"]
    colors = ['r', 'g', 'b']  # x, y, z axes
    styles = ['-', '--', ':']  # distinguish different frames

    all_points = [origin]

    # Draw axes for each frame
    for R, label, style in zip(frames, labels, styles):
        for i in range(3):  # x, y, z
            axis_vec = R[:, i] * axis_len
            end = origin + axis_vec
            all_points.append(end)
            ax.plot(
                [origin[0], end[0]],
                [origin[1], end[1]],
                [origin[2], end[2]],
                linestyle=style,
                color=colors[i],
                label=f"{label} - {['X','Y','Z'][i]}"
            )
        ax.text(*origin, label, fontsize=10)

    # Compute bounding box
    all_points = np.array(all_points)
    min_vals = all_points.min(axis=0) - margin
    max_vals = all_points.max(axis=0) + margin

    ax.set_xlim(min_vals[0], max_vals[0])
    ax.set_ylim(min_vals[1], max_vals[1])
    ax.set_zlim(min_vals[2], max_vals[2])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Rotation Frames at Shared Origin')
    ax.legend(fontsize=7, loc='upper left')
    plt.tight_layout()
    plt.show()

# def plottt(R_V_axes, R_O_axes):
#     axes = ['X', 'Y', 'Z']
#     colors = ['r', 'g', 'b']

#     for axis in range(3):  # For each of the X, Y, Z axes
#         plt.figure(figsize=(12, 4))
#         for dim in range(3):  # For x/y/z component of the axis
#             plt.plot(R_V_axes[:, axis, dim], label=f"R_V axis {axes[axis]} [{axes[dim]}]", linestyle='--', color=colors[dim])
#             plt.plot(R_O_axes[:, axis, dim], label=f"R_O axis {axes[axis]} [{axes[dim]}]", linestyle='-', color=colors[dim])
#         plt.title(f"World-space Direction of {axes[axis]}-Axis Over Time")
#         plt.xlabel("Frame")
#         plt.ylabel("Component Value")
#         plt.legend()
#         plt.grid()
#         plt.tight_layout()
#         plt.show()

# def plottt(R_V_axes, R_O_axes):
#     axes = ['X', 'Y', 'Z']
#     colors = ['r', 'g', 'b']
    
#     plt.figure(figsize=(12, 6))

#     for dim in range(3):  # dim = 0:x, 1:y, 2:z component
#         # Plot R_O direction of X, Y, Z axes
#         for axis in range(3):
#             plt.plot(
#                 R_O_axes[:, axis, dim], 
#                 label=f"R_O {axes[axis]}-axis [{axes[dim]}]", 
#                 linestyle='-', 
#                 color=colors[dim], 
#                 alpha=0.4
#             )

#         # Plot R_V direction of X, Y, Z axes
#         for axis in range(3):
#             plt.plot(
#                 R_V_axes[:, axis, dim], 
#                 label=f"R_V {axes[axis]}-axis [{axes[dim]}]", 
#                 linestyle='--', 
#                 color=colors[dim]
#             )

#     plt.title("Component-wise Comparison of All Axes Over Time")
#     plt.xlabel("Frame")
#     plt.ylabel("Component Value")
#     plt.legend(loc="upper right", fontsize='small')
#     plt.grid()
#     plt.tight_layout()
#     plt.show()


# def plottt(R_V_axes, R_O_axes):
#     axes = ['X', 'Y', 'Z']
#     colors = ['r', 'g', 'b']
#     plt.figure(figsize=(12, 6))

#     for i in range(3):  # For X, Y, Z axes
#         # Compute dot product between corresponding axes over time
#         dots = np.einsum('ij,ij->i', R_O_axes[:, i, :], R_V_axes[:, i, :])
#         dots = np.clip(dots, -1.0, 1.0)  # prevent numerical errors
#         angles = np.degrees(np.arccos(dots))

#         plt.plot(angles, label=f"{axes[i]}-axis angle diff", color=colors[i])

#     plt.title("Angle Between R_O and R_V Axes Over Time")
#     plt.xlabel("Frame")
#     plt.ylabel("Angle Difference (degrees)")
#     plt.legend()
#     plt.grid()
#     plt.tight_layout()
#     plt.show()

# def plottt(R_V_axes, R_O_axes):
#     axes = ['X', 'Y', 'Z']
#     colors = ['r', 'g', 'b']

#     plt.figure(figsize=(12, 6))

#     for i in range(3):  # For X, Y, Z axes
#         # Compute magnitude of each axis direction over time
#         mag_RV = np.linalg.norm(R_V_axes[:, i, :], axis=1)
#         mag_RO = np.linalg.norm(R_O_axes[:, i, :], axis=1)

#         plt.plot(mag_RO, color=colors[i], linestyle='-', label=f'R_O {axes[i]}-axis')
#         plt.plot(mag_RV, color=colors[i], linestyle='--', label=f'R_V {axes[i]}-axis')

#     plt.title("Magnitude of World-Space Axes Over Time")
#     plt.xlabel("Frame")
#     plt.ylabel("Axis Direction Magnitude")
#     plt.legend()
#     plt.grid()
#     plt.tight_layout()
#     plt.show()

import numpy as np

def plottt(R_V_axes, R_O_axes, threshold=0.95):
    axes = ['X', 'Y', 'Z']
    mappings = []

    for frame in range(R_O_axes.shape[0]):
        mapping = {}
        used_target_axes = set()
        for i in range(3):  # for each R_O axis
            best_dot = None
            best_j = None
            flip = False
            for j in range(3):  # compare with each R_V axis
                if j in used_target_axes:
                    continue  # avoid duplicate matches
                dot = np.dot(R_O_axes[frame, i], R_V_axes[frame, j])
                if best_dot is None or abs(dot) > abs(best_dot):
                    best_dot = dot
                    best_j = j
                    flip = dot < 0
            if best_j is None:
                raise RuntimeError(f"Could not match R_O axis {axes[i]} at frame {frame}")
            used_target_axes.add(best_j)
            mapping[axes[i]] = {
                "mapped_to": axes[best_j],
                "flip": flip,
                "dot": best_dot,
            }
        mappings.append(mapping)

    return mappings




def plot_axis_angle_changes(R_V_axes, R_O_axes):
    """
    Plots angular change of each axis over time relative to frame 0.
    R_V_axes, R_O_axes: [T, 3, 3] arrays (T = time, axes = 3, components = 3)
    """
    T = R_V_axes.shape[0]
    axes_labels = ['X', 'Y', 'Z']
    colors = ['r', 'g', 'b']

    plt.figure(figsize=(12, 6))
    for i in range(3):  # for each axis (X, Y, Z)
        angles_RV = []
        angles_RO = []
        ref_axis_RV = R_V_axes[0, i]
        ref_axis_RO = R_O_axes[0, i]

        for t in range(T):
            a1 = R_V_axes[t, i]
            a2 = R_O_axes[t, i]

            angle_rv = np.arccos(np.clip(np.dot(a1, ref_axis_RV), -1.0, 1.0))
            angle_ro = np.arccos(np.clip(np.dot(a2, ref_axis_RO), -1.0, 1.0))

            angles_RV.append(np.degrees(angle_rv))
            angles_RO.append(np.degrees(angle_ro))

        plt.plot(angles_RV, label=f"R_V {axes_labels[i]}", color=colors[i], linestyle='--')
        plt.plot(angles_RO, label=f"R_O {axes_labels[i]}", color=colors[i], linestyle='-')

    plt.xlabel("Frame")
    plt.ylabel("Angular Change from t=0 (degrees)")
    plt.title("Per-Axis Angular Drift Over Time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()




import numpy as np
import matplotlib.pyplot as plt

# def plottt(R_V_axes, R_O_axes):
#     axes = ['X', 'Y', 'Z']
#     colors = ['r', 'g', 'b']
#     plt.figure(figsize=(12, 6))

#     for i in range(3):  # R_O axes
#         for j in range(3):  # R_V axes
#             # Dot product between R_O axis i and R_V axis j
#             dots = np.einsum('ij,ij->i', R_O_axes[:, i, :], R_V_axes[:, j, :])
#             label = f"R_O {axes[i]} • R_V {axes[j]}"
#             linestyle = '-' if i == j else '--'
#             plt.plot(dots, label=label, linestyle=linestyle, color=colors[j], alpha=0.8)

#     plt.title("Dot Products Between R_O and R_V Axes")
#     plt.xlabel("Frame")
#     plt.ylabel("Dot Product")
#     plt.ylim([-1.05, 1.05])
#     plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
#     plt.grid()
#     plt.tight_layout()
#     plt.show()



def plot_xyz(rotvecs):
    # Convert to rotation matrices
    rots = R.from_rotvec(rotvecs).as_matrix()  # shape: (N, 3, 3)

    # Set origins along a line
    N = rots.shape[0]
    t = np.linspace(0, 5, N)
    origins = np.stack((t, np.zeros_like(t), np.zeros_like(t)), axis=1)

    # Plot setup
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    colors = ['r', 'g', 'b']
    labels = ['X', 'Y', 'Z']

    for i in range(N):
        for j in range(3):  # for each axis
            vec = rots[i][:, j]  # get axis j of rotation i
            ax.quiver(
                origins[i, 0], origins[i, 1], origins[i, 2],
                vec[0], vec[1], vec[2],
                length=0.4, normalize=True, color=colors[j], alpha=0.9
            )

    # Axis settings
    ax.set_title("Local Coordinate Frames (Rotation Axes)", fontsize=14)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_xlim([0, 6])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.view_init(elev=30, azim=120)
    plt.tight_layout()
    plt.show()
