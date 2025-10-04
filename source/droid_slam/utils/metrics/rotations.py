import numpy as np
import plotly.graph_objects as go
import torch

from droid_slam.utils.metrics.utils_transfom import matrot2aa


def inverse_quaternion(q):
    # q: w, x, y, z
    q = q.clone()
    q[1:] *= -1
    return q


def rotate_points_by_quaternion(points, quaternion):
    """
    points: Nx3: [[x, y, z], ...]
    quaternion: w, x, y, z
    """

    # Normalize the quaternion
    quaternion_norm = torch.sqrt(torch.sum(quaternion ** 2))
    quaternion = quaternion / quaternion_norm

    # Invert the quaternion
    q_inv = inverse_quaternion(quaternion)

    # Convert points to quaternions (scalar part is zero)
    points_quat = torch.zeros(points.shape[0], 4)
    points_quat[:, 1:] = points

    # Rotate points
    # q * p * q_inv (using quaternion multiplication)
    rotated_points = quat_mul(
        quat_mul(quaternion, points_quat), q_inv)

    # Return only the vector part of the quaternion
    return rotated_points[:, 1:]


def quat_mul(q1, q2):
    """
    q1: Nx4 or (4, ): [[w, x, y, z], ...]
    q2: Nx4 or (4, : [[w, x, y, z], ...]
    """
    if q1.dim() == 1:
        q1 = q1.unsqueeze(0)
    if q2.dim() == 1:
        q2 = q2.unsqueeze(0)

    # Expand q1 or q2 if necessary (single quaternion against a batch)
    if q1.shape[0] != q2.shape[0]:
        if q1.shape[0] == 1:
            q1 = q1.expand(q2.shape[0], -1)
        elif q2.shape[0] == 1:
            q2 = q2.expand(q1.shape[0], -1)

    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack((w, x, y, z), dim=1)


def quaternion_to_rotation_matrix(quat):
    """Convert a quaternion into a rotation matrix."""
    w, x, y, z = quat
    return np.array([
        [1 - 2 * y ** 2 - 2 * z ** 2, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x ** 2 - 2 * z ** 2, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x ** 2 - 2 * y ** 2]
    ])


def test_inverse_quaternion():
    quaternion = torch.tensor([1.0, 2.0, 3.0, 4.0])
    expected = torch.tensor([1.0, -2.0, -3.0, -4.0])
    result = inverse_quaternion(quaternion)
    assert torch.allclose(result, expected), "Inverse quaternion calculation failed."


def test_rotate_by_quaternion_identity():
    points = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    quaternion = torch.tensor([1.0, 0.0, 0.0, 0.0])  # Identity quaternion
    expected = points  # No rotation should occur
    result = rotate_points_by_quaternion(points, quaternion)
    assert torch.allclose(result, expected), "Rotation by identity quaternion failed."


def test_basic_rotation():
    points = torch.tensor([[1, 0, 0]], dtype=torch.float32)  # Point along x-axis
    quaternion = torch.tensor([0.7071068, 0, 0.7071068, 0], dtype=torch.float32)  # 90 degrees around z-axis
    expected = torch.tensor([[0, 0, -1.0]], dtype=torch.float32)  # Should rotate to y-axis
    rotated = rotate_points_by_quaternion(points, quaternion)
    assert torch.allclose(rotated, expected, atol=1e-6)


def test_no_rotation():
    points = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
    quaternion = torch.tensor([1, 0, 0, 0], dtype=torch.float32)  # Neutral quaternion
    rotated = rotate_points_by_quaternion(points, quaternion)
    assert torch.allclose(rotated, points)


def test_normalization():
    points = torch.tensor([[1, 0, 0]], dtype=torch.float32)
    quaternion = torch.tensor([2, 0, 0, 0], dtype=torch.float32)  # Not normalized
    expected = torch.tensor([[1, 0, 0]], dtype=torch.float32)
    rotated = rotate_points_by_quaternion(points, quaternion)
    assert torch.allclose(rotated, expected)


def test_inverse_rotation():
    points = torch.tensor([[1, 0, 0]], dtype=torch.float32)
    quaternion = torch.tensor([0.7071068, 0.7071068, 0, 0], dtype=torch.float32)  # 90 degrees around x-axis
    q_inv = inverse_quaternion(quaternion)
    rotated = rotate_points_by_quaternion(points, quaternion)
    restored = rotate_points_by_quaternion(rotated, q_inv)
    assert torch.allclose(restored, points, atol=1e-6)


def test_edge_cases():
    points = torch.tensor([[0, 0, 0], [1, 2, 3]], dtype=torch.float32)
    zero_quaternion = torch.tensor([0, 0, 0, 0], dtype=torch.float32)  # Zero quaternion
    large_quaternion = torch.tensor([1000, 2000, 3000, 4000], dtype=torch.float32)  # Large values
    # Testing rotation with zero quaternion should result in zeros or NANs depending on implementation
    # Testing rotation with large quaternion should still normalize and rotate correctly
    rotated_zero = rotate_points_by_quaternion(points, zero_quaternion)
    rotated_large = rotate_points_by_quaternion(points, large_quaternion)
    assert torch.all(torch.isnan(rotated_zero) | (rotated_zero == 0))
    assert torch.allclose(rotated_large[:, 1:], points, atol=1e-6)


def test_quat_mul_identity():
    q1 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    q2 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    expected = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    result = quat_mul(q1, q2)
    assert torch.allclose(result, expected), "Quaternion multiplication with identity failed."


def test_quat_mul():
    q1 = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    q2 = torch.tensor([[5.0, 6.0, 7.0, 8.0]])
    # Calculated using the given formula or from a trusted software
    expected = torch.tensor([[-60.0, 12.0, 30.0, 24.0]])
    result = quat_mul(q1, q2)
    assert torch.allclose(result, expected), "Quaternion multiplication calculation failed."


def quaternion_to_euler(quat):
    """transforms quaternion to euler angles

    Args:
        quat (torch.tensor): Nx4 or (4, )
    """


def unreal_joint_pos_to_right_handed(points):
    """
    points: Nx3: [[x, y, z], ...]
    """
    points = points.clone()
    points[:, 0] *= -1

    # quat x-axis 90 degree
    # quat = torch.tensor([np.sin(np.pi/4), np.sin(np.pi/4), 0.0, 0.0])
    # points = rotate_points_by_quaternion(points, quat)

    return points


def unreal_joint_quat_to_right_handed(quat):
    """
    quat: tensor: Nx4 or (4, )
    """
    if quat.dim() == 1:
        quat = quat.unsqueeze(0)
    quat = quat.clone()
    quat[:, 2:] *= -1

    # quat x-axis 90 degree
    # rot_quat = torch.tensor([np.sin(np.pi/4), np.sin(np.pi/4), 0.0, 0.0])
    # quat = quat_mul(quat, rot_quat)

    return quat

def angle_between(rot_mat1: torch.Tensor, rot_mat2: torch.Tensor):
    r"""
    https://github.dev/Xinyu-Yi/PIP/blob/0e8df58d3b67ac5922626d72e9d6b74a068df108/articulate/math/angular.py#L84

    Calculate the angle in radians between two rotations. (torch, batch)

    :param rot1: Rotation matrix 1 that can reshape to [batch_size, rep_dim].
    :param rot2: Rotation matrix 2 that can reshape to [batch_size, rep_dim].
    :param rep: The rotation representation used in the input.
    :return: Tensor in shape [batch_size] for angles in radians.
    """
    offsets = rot_mat1.transpose(1, 2).bmm(rot_mat2)
    angles = matrot2aa(offsets).norm(dim=1)
    return angles

def radian_to_degree(q):
    r"""
    Convert radians to degrees.
    """
    return q * 180.0 / np.pi

def plot_poses(points, quaternions, axis_length=0.05):
    fig = go.Figure()

    # For each point and quaternion, plot the corresponding axes
    for point, quat in zip(points, quaternions):
        R = quaternion_to_rotation_matrix(quat)
        # Define start and end points for each axis
        for i in range(3):  # X, Y, Z axes
            end_point = point + axis_length * R[:, i]
            fig.add_trace(go.Scatter3d(
                x=[point[0], end_point[0]],
                y=[point[1], end_point[1]],
                z=[point[2], end_point[2]],
                mode='lines',
                line=dict(width=5, color=['red', 'green', 'blue'][i])
            ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(nticks=4, range=[-1, 1]),
            yaxis=dict(nticks=4, range=[-1, 1]),
            zaxis=dict(nticks=4, range=[-1, 1]),
            aspectmode='cube',
        ),
        coloraxis_showscale=False,
        title_text="3D Pose Visualization".title(),
        showlegend=False
    )

    # visualize xyz axes
    axes = {
        'x': {'color': 'red', 'vec': [axis_length, 0, 0]},
        'y': {'color': 'green', 'vec': [0, axis_length, 0]},
        'z': {'color': 'blue', 'vec': [0, 0, axis_length]}
    }

    # Add axes as lines
    for k, v in axes.items():
        fig.add_trace(go.Scatter3d(
            x=[0, v['vec'][0]],
            y=[0, v['vec'][1]],
            z=[0, v['vec'][2]],
            mode='lines',
            line=dict(color=v['color'], width=5),
            name=f'{k}-axis'
        ))

        # Adding cones to indicate arrow direction (axes)
        fig.add_trace(go.Cone(
            x=[v['vec'][0]],
            y=[v['vec'][1]],
            z=[v['vec'][2]],
            u=[v['vec'][0]],
            v=[v['vec'][1]],
            w=[v['vec'][2]],
            sizemode="absolute",
            sizeref=0.5 * axis_length,
            anchor="tip",
            showscale=False,
            colorscale=[[0, v['color']], [1, v['color']]]
        ))
    fig.show()
