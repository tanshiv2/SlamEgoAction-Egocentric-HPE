import torch
from smplx.lbs import transform_mat
from torch.nn import functional as F

from droid_slam.utils import tgm_conversion as tgm
from droid_slam.utils.tgm_conversion import convert_points_to_homogeneous, convert_points_from_homogeneous


def bgs(d6s):
    d6s = d6s.reshape(-1, 2, 3).permute(0, 2, 1)
    bsz = d6s.shape[0]
    b1 = F.normalize(d6s[:, :, 0], p=2, dim=1)
    a2 = d6s[:, :, 1]
    c = torch.bmm(b1.view(bsz, 1, -1), a2.view(bsz, -1, 1)).view(bsz, 1) * b1
    b2 = F.normalize(a2 - c, p=2, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    return torch.stack([b1, b2, b3], dim=-1)


def matrot2sixd(pose_matrot):
    '''
    :param pose_matrot: Nx3x3
    :return: pose_6d: Nx6
    '''
    pose_6d = torch.cat([pose_matrot[:, :3, 0], pose_matrot[:, :3, 1]], dim=1)
    return pose_6d


def aa2matrot(pose):
    '''
    :param Nx3
    :return: pose_matrot: Nx3x3
    '''
    pose_body_matrot = tgm.angle_axis_to_rotation_matrix(pose)[:, :3, :3].contiguous()  # .view(bs, num_joints*9)
    return pose_body_matrot


def aa2sixd(pose_aa):
    '''
    :param pose_aa Nx3
    :return: pose_6d: Nx6
    '''
    pose_matrot = aa2matrot(pose_aa)
    pose_6d = matrot2sixd(pose_matrot)
    return pose_6d


def aa2sixd_batch(pose_aa):
    '''
    Transform axis angle representations to 6D pose representations in batch.
    This version manually handles batches by iterating over the first dimension.

    :param pose_aa: Tensor of shape [..., 3] containing batches of axis-angle rotations.
    :return: Tensor of shape [..., 6] containing the transformed 6D representations.
    '''
    # Flatten the input to a 2D tensor of shape (N, 3) where N is the product of all dimensions except the last one
    original_shape = pose_aa.shape
    pose_aa_flat = pose_aa.view(-1, 3)

    # Process each item in the batch individually if the underlying functions do not support batching
    results = []
    for item in pose_aa_flat:
        matrot = aa2matrot(item.unsqueeze(0))
        pose_6d = matrot2sixd(matrot)
        results.append(pose_6d)

    # Stack all results and reshape them to the original batch shape with the new last dimension
    pose_6d_batch = torch.cat(results, dim=0)
    final_shape = original_shape[:-1] + (original_shape[-1] * 2,)
    pose_6d_batch = pose_6d_batch.view(final_shape)

    return pose_6d_batch


def sixd2matrot(pose_6d):
    '''
    :param pose_6d: Nx6
    :return: pose_matrot: Nx3x3
    '''
    # Normalize rot_vec_1
    rot_vec_1 = pose_6d[:, :3]
    rot_vec_1 = rot_vec_1 / torch.norm(rot_vec_1, dim=-1, keepdim=True)

    # Orthogonalize rot_vec_2 with respect to rot_vec_1
    rot_vec_2 = pose_6d[:, 3:6]
    dot_product = torch.sum(rot_vec_1 * rot_vec_2, dim=-1, keepdim=True)
    rot_vec_2 = rot_vec_2 - dot_product * rot_vec_1

    # Normalize rot_vec_2
    rot_vec_2 = rot_vec_2 / torch.norm(rot_vec_2, dim=-1, keepdim=True)

    # Compute rot_vec_3
    rot_vec_3 = torch.cross(rot_vec_1, rot_vec_2)

    # Stack to form the rotation matrix
    pose_matrot = torch.stack([rot_vec_1, rot_vec_2, rot_vec_3], dim=-1)

    return pose_matrot


def matrot2aa(pose_matrot):
    '''
    :param pose_matrot: Nx3x3
    :return: Nx3
    '''
    bs = pose_matrot.size(0)
    homogen_matrot = F.pad(pose_matrot, [0, 1])
    pose = tgm.rotation_matrix_to_angle_axis(homogen_matrot)
    return pose


def sixd2aa(pose_6d, batch=False):
    '''
    :param pose_6d: Nx6
    :return: pose_aa: Nx3
    '''
    if batch:
        B, J, C = pose_6d.shape
        pose_6d = pose_6d.reshape(-1, 6)
    pose_matrot = sixd2matrot(pose_6d)
    pose_aa = matrot2aa(pose_matrot)
    if batch:
        pose_aa = pose_aa.reshape(B, J, 3)
    return pose_aa


def normalize_global_pose(global_translation, global_orientation):
    """
    Normalize the global translation and orientation to be normalized by the first position.

    Specifically, the orientation of the first pose is inverted to have a canonical orientation.
    Then the global translation is normalized by the first position.

    :param global_translation: B x T x 3
    :param global_orientation: B x T x 3
    """
    raise NotImplementedError

    # Normalize the global translation
    global_translation = global_translation - global_translation[:, 0, :]

    first_orientation_aa = global_orientation[:, 0, :]
    first_orientation_rot_mat = 0

    return global_translation, global_orientation


def calculate_relative_poses_and_orientations(abs_orientations, abs_positions):
    # abs_orientations: B x N x 3 x 3
    # abs_positions: B x N x 3
    B, N = abs_positions.shape[:2]
    homo_points = convert_points_to_homogeneous(abs_positions.view(-1, 3)).view(B, N, -1)
    homo_rots = torch.nn.functional.pad(abs_orientations, (0, 0, 0, 1, 0, 0))

    homo_points = homo_points.unsqueeze(-1)  # Adding an extra dimension for concatenation
    transformations = torch.cat((homo_rots, homo_points), dim=-1)  # Shape: [B, N, 4, 4]

    # Calculate relative transformations
    # Need to adjust slicing to be compatible for bmm:
    transformations_inv = torch.inverse(transformations[:, :-1])  # Shape: [B, N-1, 4, 4]
    transformations_next = transformations[:, 1:]  # Shape: [B, N-1, 4, 4]

    rel_trans = torch.matmul(transformations_inv, transformations_next)

    rots = torch.cat((abs_orientations[:, 0].unsqueeze(1), rel_trans[:, :, :3, :3]), dim=1)
    # points = torch.cat(
    #     (torch.zeros(B, 1, 3, device=rel_trans.device), convert_points_from_homogeneous(rel_trans[:, :, :, 3])), dim=1)
    points = torch.cat((abs_positions[:, 0].unsqueeze(1) , convert_points_from_homogeneous(rel_trans[:, :, :, 3])), dim=1)

    return points, rots


def batch_rigid_transform_rel(
        rot_mats,
        joints,
        parents,
        dtype=torch.float32
):
    """
    Applies a batch of rigid transformations a series of relative poses

    Parameters
    ----------
    rot_mats : torch.tensor BxNx3x3
        Tensor of rotation matrices
    joints : torch.tensor BxNx3
        Locations of joints
    parents : torch.tensor BxN
        The kinematic tree of each object, since it is a series of poses its typically a chain.
    dtype : torch.dtype, optional:
        The data type of the created tensors, the default is torch.float32

    Returns
    -------
    posed_joints : torch.tensor BxNx3
        The locations of the joints after applying the pose rotations
    rel_transforms : torch.tensor BxNx4x4
        The relative (with respect to the root joint) rigid transformations
        for all the joints
    """

    joints = torch.unsqueeze(joints, dim=-1)

    rel_joints = joints.clone()

    transforms_mat = transform_mat(
        rot_mats.reshape(-1, 3, 3),
        rel_joints.reshape(-1, 3, 1)).reshape(-1, joints.shape[1], 4, 4)

    transform_chain = [transforms_mat[:, 0]]
    for i in range(1, parents.shape[0]):
        # Subtract the joint location at the rest pose
        # No need for rotation, since it's identity when at rest
        curr_res = torch.matmul(transform_chain[parents[i]],
                                transforms_mat[:, i])
        transform_chain.append(curr_res)

    transforms = torch.stack(transform_chain, dim=1)

    # The last column of the transformations contains the posed joints
    posed_joints = transforms[:, :, :3, 3]

    joints_homogen = F.pad(joints, [0, 0, 0, 1])

    rel_transforms = transforms - F.pad(
        torch.matmul(transforms, joints_homogen), [3, 0, 0, 0, 0, 0, 0, 0])

    return posed_joints, rel_transforms
