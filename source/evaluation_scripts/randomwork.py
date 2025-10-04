import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
# from validate_egoreal import quaternions_wxyz_to_rotmats
from scipy.spatial.transform import Rotation as R
import torch

def plot_rotations_with_origins(R, P, axis_length=0.2, figsize=(8, 8)):
    """
    Plot rotation matrices as coordinate frames at given origins.
    
    Args:
        R (np.ndarray): Rotation matrices, shape (N, 3, 3)
        P (np.ndarray): Origin points, shape (N, 3)
        axis_length (float): Length of each axis vector
        figsize (tuple): Size of the plot
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(P[:, 0], P[:, 1], P[:, 2], color='k', linewidth=1.5, label="Trajectory")
    
    for i in range(len(R)):
        origin = P[i]
        rot = R[i]
        
        # Each column of R is a basis vector (x, y, z)
        x_axis = rot[:, 0] * axis_length
        y_axis = rot[:, 1] * axis_length
        z_axis = rot[:, 2] * axis_length
        
        ax.quiver(*origin, *x_axis, color='r', linewidth=1)
        ax.quiver(*origin, *y_axis, color='g', linewidth=1)
        ax.quiver(*origin, *z_axis, color='b', linewidth=1)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Rotation Frames at Positions")
    ax.set_box_aspect([1,1,1])  # Equal aspect ratio

    # Optional: adjust view
    ax.view_init(elev=30, azim=45)
    
    plt.tight_layout()
    plt.show()
    plt.savefig("fpsdofpsofsp.png")
    plt.close()

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np


def plot_forward_vectors(R, P, vec_length=0.2, figsize=(8, 8), show_line=True):
    """
    Plot only the forward (Z) vectors from given rotation matrices at each origin.
    
    Args:
        R (np.ndarray): Rotation matrices, shape (N, 3, 3)
        P (np.ndarray): Origin points, shape (N, 3)
        vec_length (float): Length of each forward vector
        figsize (tuple): Plot size
        show_line (bool): Whether to connect origins with a line
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # Optional: show trajectory line
    if show_line:
        ax.plot(P[:, 0], P[:, 1], P[:, 2], color='gray', linewidth=1, label='Trajectory')

    for i in range(len(R)):
        origin = P[i]
        forward = R[i][:, 1] * vec_length  # Z-axis is the forward direction
        ax.quiver(*origin, *forward, color='b', linewidth=1)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Forward Vectors from Rotation Matrices")
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=30, azim=45)
    plt.legend()
    plt.tight_layout()
    plt.show()
    plt.savefig("fpsdofpsofsp.png")

def set_axes_equal(ax):
    '''Make axes of 3D plot have equal scale.'''
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    max_range = max([x_range, y_range, z_range])

    x_middle = (x_limits[0] + x_limits[1]) / 2
    y_middle = (y_limits[0] + y_limits[1]) / 2
    z_middle = (z_limits[0] + z_limits[1]) / 2

    ax.set_xlim3d([x_middle - max_range / 2, x_middle + max_range / 2])
    ax.set_ylim3d([y_middle - max_range / 2, y_middle + max_range / 2])
    ax.set_zlim3d([z_middle - max_range / 2, z_middle + max_range / 2])


def plot_rotvec_frame(center, rotvec, ax=None, scale=0.1, label_prefix="PCA"):
    """
    Plot the 3D axes defined by a rotation vector, originating at the center.
    """
    if isinstance(center, torch.Tensor):
        center = center.detach().cpu().numpy()
    if isinstance(rotvec, torch.Tensor):
        rotvec = rotvec.detach().cpu().numpy()

    # Convert rotvec to rotation matrix
    R_mat = R.from_rotvec(rotvec).as_matrix()  # (3, 3)

    # Get rotated basis vectors
    x_axis = R_mat @ np.array([1, 0, 0]) * scale
    y_axis = R_mat @ np.array([0, 1, 0]) * scale
    z_axis = R_mat @ np.array([0, 0, 1]) * scale

    # Prepare axis
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

    # Plot arrows from center
    ax.quiver(*center, *x_axis, color='r', label=f'{label_prefix} X (Right)')
    ax.quiver(*center, *y_axis, color='g', label=f'{label_prefix} Y (Forward)')
    ax.quiver(*center, *z_axis, color='b', label=f'{label_prefix} Z (Up)')

    return ax


def plot_3d_verts(vertices, pelvis_joint, pelvis_vertices, center=None, normal=None, rotvec=None, plane_size=0.1):
    import numpy as np
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    # Assume: vertices is (N, 3)
    # vertices = np.random.rand(10475, 3)  # or your actual mesh vertices
    if hasattr(vertices, 'detach'):
        vertices = vertices.detach().cpu().numpy()
    if pelvis_vertices is not None and hasattr(pelvis_vertices, 'detach'):
        pelvis_vertices = pelvis_vertices.detach().cpu().numpy()

    if center is not None and hasattr(center, 'detach'):
        center = center.detach().cpu().numpy()
    if normal is not None and hasattr(normal, 'detach'):
        normal = normal.detach().cpu().numpy()
    if rotvec is not None and hasattr(rotvec, 'detach'):
        rotvec = rotvec.detach().cpu().numpy()
    if pelvis_joint is not None and hasattr(pelvis_joint, 'detach'):
        pelvis_joint = pelvis_joint.detach().cpu().numpy()

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], color='gray', s=0.5)
    ax.scatter(pelvis_vertices[:, 0], pelvis_vertices[:, 1], pelvis_vertices[:, 2], color='red', s=3)

    ax.scatter(pelvis_joint[0], pelvis_joint[1], pelvis_joint[2], color='orange', s=3)

    if center is not None:
        ax.scatter(center[0], center[1], center[2], color='blue', s=50, label='Center')

    if normal is not None and center is not None:
        ax.quiver(
            center[0], center[1], center[2],
            normal[0], normal[1], normal[2],
            length=plane_size * 2, color='green', normalize=True, label='Normal'
        )
            # Create two perpendicular vectors to the normal
        n = normal / np.linalg.norm(normal)
        if np.allclose(n, [0, 0, 1]):
            v = np.array([1, 0, 0])
        else:
            v = np.cross(n, [0, 0, 1])
            v /= np.linalg.norm(v)
        u = np.cross(n, v)

        half_size = plane_size / 2
        corners = np.array([
            center + half_size * (u + v),
            center + half_size * (u - v),
            center + half_size * (-u - v),
            center + half_size * (-u + v),
            center + half_size * (u + v),  # Close the loop
        ])

        ax.plot(corners[:, 0], corners[:, 1], corners[:, 2], color='cyan', alpha=0.5)

        # plot_rotvec_frame(ax, center, rotvec)
        # Convert rotvec to rotation matrix
        R_mat = R.from_rotvec(rotvec).as_matrix()  # (3, 3)
        scale = 0.1
        label_prefix = "PCA"

        # Get rotated basis vectors
        x_axis = R_mat @ np.array([1, 0, 0]) * scale
        y_axis = R_mat @ np.array([0, 1, 0]) * scale
        z_axis = R_mat @ np.array([0, 0, 1]) * scale

        # Plot arrows from center
        ax.quiver(*center, *x_axis, color='r', label=f'{label_prefix} X (Right)')
        ax.quiver(*center, *y_axis, color='g', label=f'{label_prefix} Y (Forward)')
        ax.quiver(*center, *z_axis, color='b', label=f'{label_prefix} Z (Up)')




    set_axes_equal(ax)


    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    plt.title("SMPL-X Mesh Vertices")

    plt.show()
    plt.savefig("fpsdofpsofsp.png")
