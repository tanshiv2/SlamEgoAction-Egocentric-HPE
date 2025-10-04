import numpy as np
import smplx
import torch
import trimesh
import pyrender
import sys
sys.path.append('droid_slam')
import os
import os.path as osp
import argparse

import numpy as np
import torch
import smplx
from smplx.lbs import batch_rodrigues

# Add pyvirtualdisplay for headless rendering
from pyvirtualdisplay import Display
import sys
from scipy.spatial.transform import Rotation as R
from evo.tools import file_interface
from evo.core.trajectory import PosePath3D, PoseTrajectory3D
from utils.dataset.egoreal_handler import write_egosimreal_trajectory_file




# Set environment variable for headless rendering
os.environ["PYGLET_HEADLESS"] = "true"

CLOSE_JOINTS = {
    "Head": ["left_eye_brow3", "right_eye_brow3"],
    "Pelvis": ["pelvis"],
    # "LeftHand": ["left_wrist"],
    # "RightHand": ["right_wrist"],
    # "RightKnee": ["right_knee"],
    # "LeftKnee": ["left_knee"]
}

CLOSE_VERTICES = {
    # "Head": ,
    # "Pelvis": ,
    "LeftHand": 4815,
    "RightHand": 7547,
    "RightKnee": 6437,
    "LeftKnee": 3677
}

def create_model(model_folder, model_type, gender, use_face_contour, num_betas,
                  num_expression_coeffs, ext):
    return smplx.create(model_folder, model_type=model_type,
                         gender=gender, use_face_contour=use_face_contour,
                         num_betas=num_betas,
                         num_expression_coeffs=num_expression_coeffs,
                         ext=ext, use_pca=False)
    

def read_gt(data_path):
    # Load SMPL-X data
    data = np.load(data_path, allow_pickle=True)

    # Extract key parameters
    poses = data["poses"]  # Shape (num_frames, 165)
    trans = data["trans"]  # Shape (num_frames, 3)
    betas = data["betas"]  # Shape (16,)
    gender = data["gender"].item()  # 'male', 'female', or 'neutral'

    print(f"Gender: {gender}, Frames: {poses.shape[0]}")

    return poses, trans, betas

def track_vertex_across_frames(model, gender, betas, poses, trans, vertex_id, position, frame_id=None):
    """
    Generator to track a specific vertex across multiple frames.
    
    Parameters:
        - model_folder: Path to SMPL-X model files
        - model_type: Type of model ('smplx', 'smpl', etc.)
        - gender: Model gender ('male', 'female', 'neutral')
        - betas: Shape parameters (1, num_betas)
        - poses: Pose parameters (num_frames, 165)
        - trans: Global translations (num_frames, 3)
        - vertex_id: Index of the vertex to track
    
    Yields:
        - Tracked vertex position for each frame
    """
    
    # Convert betas to tensor (same shape for all frames)

    # expression = None
    # if sample_shape:
    #     betas = torch.randn([1, model.num_betas], dtype=torch.float32)
    # if sample_expression:
    #     expression = torch.randn(
    #         [1, model.num_expression_coeffs], dtype=torch.float32)

    betas_tensor = torch.tensor(betas, dtype=torch.float32).unsqueeze(0)

    if frame_id is not None:
        poses = poses[frame_id: frame_id+1]

    print(poses.shape)
    counter = 0


    for f in range(poses.shape[0]):  # Loop through frames
        counter += 1
        if counter % 1000 == 0:
            print('{} frames processed'.format(counter))

        global_orient = torch.tensor(poses[f, :3], dtype=torch.float32).unsqueeze(0)
        # print(global_orient.shape)
        body_pose = torch.tensor(poses[f, 3:66], dtype=torch.float32).unsqueeze(0)
        # print(body_pose.shape)
        jaw_pose = torch.tensor(poses[f, 66:69], dtype=torch.float32).unsqueeze(0)  
        leye_pose = torch.tensor(poses[f, 69:72], dtype=torch.float32).unsqueeze(0)
        reye_pose = torch.tensor(poses[f, 72:75], dtype=torch.float32).unsqueeze(0)
        lhand_pose = torch.tensor(poses[f, 75:120], dtype=torch.float32).unsqueeze(0)
        rhand_pose = torch.tensor(poses[f, 120:], dtype=torch.float32).unsqueeze(0)
        transl = torch.tensor(trans[f], dtype=torch.float32).unsqueeze(0)  # Global translation
        # print(transl.shape)


        # print("poses loaded, ready for result")

        # Generate mesh for this frame
        output = model(betas=betas_tensor,
            global_orient=global_orient,
            body_pose=body_pose,
            jaw_pose=jaw_pose, 
            leye_pose=leye_pose,
            reye_pose=reye_pose, 
            left_hand_pose=lhand_pose,
            right_hand_pose=rhand_pose,
            transl=transl, return_verts=True, return_full_pose=True)
        
        vertices = output.vertices.detach().cpu().numpy().squeeze()

        if vertex_id is None:
            joints = output.joints.detach().cpu().numpy().squeeze()
            closest_vertex_id = get_closest_vertex(vertices, joints, model, position)
            print(closest_vertex_id)
            yield closest_vertex_id
        
        else:
            # Track the specific vertex
            tracked_vertex = vertices[vertex_id]
            blend_weights = model.lbs_weights
            # transforms = output.joints_transform.detach().cpu().numpy().squeeze()
            transforms = batch_rodrigues(output.full_pose.view(-1, 3))
            # print('transforms shape', transforms.shape)
            weights = blend_weights[vertex_id]
            # print('weights shape', weights.shape)
            vertex_transform = sum(weights[i] * transforms[i] for i in range(len(weights)))
            # vertex_transform[:3, :3] = vertex_transform[:3, :3]
            # vertex_transform[:3, :3] =  torch.tensor([[1,  0,  0.0], [0,  0,  1], [0, -1,  0]]) @ vertex_transform[:3, :3]

            # if f % 100 == 0:
            #     # Extract basis vectors (columns of the matrix)
            #     x_axis = vertex_transform[:, 0]  # X-direction (red)
            #     y_axis = vertex_transform[:, 1]  # Y-direction (green)
            #     z_axis = vertex_transform[:, 2]  # Z-direction (blue)

            #     # Initialize figure
            #     fig = plt.figure()
            #     ax = fig.add_subplot(111, projection='3d')

            #     # Plot the SMPL mesh
            #     mesh = Poly3DCollection(vertices[model.faces], alpha=0.2, edgecolor='k')
            #     ax.add_collection3d(mesh)

            #     # Plot the tracked vertex
            #     ax.scatter(*tracked_vertex, color='red', s=50, label="Tracked Vertex")

            #     # Plot rotation axes at the vertex
            #     scale = 1  # Adjust size
            #     ax.quiver(*tracked_vertex, *x_axis * scale, color='r', label='X-axis (red)')
            #     ax.quiver(*tracked_vertex, *y_axis * scale, color='g', label='Y-axis (green)')
            #     ax.quiver(*tracked_vertex, *z_axis * scale, color='b', label='Z-axis (blue)')

            #     # Extract the rotation axis
            #     angle, axis = R.from_matrix(vertex_transform[:3, :3]).as_rotvec(), None
            #     angle_norm = np.linalg.norm(angle)

            #     if angle_norm > 1e-6:  # To avoid division by zero
            #         axis = angle / angle_norm  # Normalize the rotation axis

            #     # Define origin and direction for quiver
            #     # origin = np.array([0, 0, 0])  # Start from origin
            #     direction = axis  # Rotation axis
            #     ax.quiver(*tracked_vertex, *direction, color='r', label='combined')


            #     # Set axis labels
            #     ax.set_xlabel("X")
            #     ax.set_ylabel("Y")
            #     ax.set_zlabel("Z")

            #     ax.legend()

            #     # Show plot
            #     plt.show()
            
            # print(tracked_vertex)


            quaternion = R.from_matrix(vertex_transform[:3, :3]).as_quat()  # (x, y, z, w)
            # Yield vertex position and orientation (quaternion)
            yield tracked_vertex, quaternion


def get_closest_vertex(vertices, joints, model, position, plot_fig=False):
    from smplx.joint_names import JOINT_NAMES  # Import the list from your module

    joint_name = CLOSE_JOINTS.get(position, 0)
    print("{0} vertex is composed of {1}".format(position, joint_name))

    joint_indices = []
    closest_vertices = np.empty((0, 3))
    for j in joint_name:
        index = JOINT_NAMES.index(j)  # Get the index
        joint_indices.append(index)
        print(f"Index of {j}: {index}")

    print('Vertices shape =', vertices.shape)
    print('Joints shape =', joints.shape)

    # neighbour_joints = joints[joint_indices]  # Nose, left eye, right eye

    for neighbour in joint_indices:
        closest_vertices = np.append(closest_vertices, [vertices[np.argmin(np.linalg.norm(vertices - joints[neighbour], axis=1))]], axis=0)
    print(closest_vertices)
    estimated_position = closest_vertices.mean(axis=0)  # Average position
    vertex_index = np.argmin(np.linalg.norm(vertices - estimated_position, axis=1))
    estimated_vertex = vertices[vertex_index]

    if plot_fig:
        import matplotlib
            # matplotlib.use('Agg')  # Use a non-interactive backend
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        mesh = Poly3DCollection(vertices[model.faces], alpha=0.1)
        face_color = (1.0, 1.0, 0.9)
        edge_color = (0, 0, 0)
        mesh.set_edgecolor(edge_color)
        mesh.set_facecolor(face_color)
        ax.add_collection3d(mesh)

        ax.scatter(estimated_vertex[0], estimated_vertex[1], estimated_vertex[2], color='r')
        # ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], color='g')
        ax.scatter(joints[joint_indices, 0], joints[joint_indices, 1], joints[joint_indices, 2], color='g')
        # plt.show()

    return vertex_index

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial.transform import Rotation as R

def visualize_vertex_rotation(vertices, faces, vertex_pos, quaternion):
    """
    Visualizes the rotation of a tracked vertex on the SMPL mesh.
    
    Parameters:
    - vertices: (N, 3) NumPy array of mesh vertices.
    - faces: (M, 3) NumPy array of face indices.
    - vertex_pos: (3,) NumPy array of the tracked vertex position.
    - quaternion: (4,) NumPy array representing the rotation as (x, y, z, w).
    """

    # Convert quaternion to rotation matrix
    rotation_matrix = R.from_quat(quaternion).as_matrix()

    # Extract basis vectors (columns of the matrix)
    x_axis = rotation_matrix[:, 0]  # X-direction (red)
    y_axis = rotation_matrix[:, 1]  # Y-direction (green)
    z_axis = rotation_matrix[:, 2]  # Z-direction (blue)

    # Initialize figure
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Plot the SMPL mesh
    mesh = Poly3DCollection(vertices[faces], alpha=0.2, edgecolor='k')
    ax.add_collection3d(mesh)

    # Plot the tracked vertex
    ax.scatter(*vertex_pos, color='red', s=50, label="Tracked Vertex")

    # Plot rotation axes at the vertex
    scale = 0.05  # Adjust size
    ax.quiver(*vertex_pos, *x_axis * scale, color='r', label='X-axis (red)')
    ax.quiver(*vertex_pos, *y_axis * scale, color='g', label='Y-axis (green)')
    ax.quiver(*vertex_pos, *z_axis * scale, color='b', label='Z-axis (blue)')

    # Set axis labels
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()

    # Show plot
    plt.show()



def main(model_folder,
         data_path,
         model_type='smplx',
         ext='npz',
         gender='neutral',
         plot_joints=False,
         num_betas=16,
         sample_shape=False,
         sample_expression=True,
         num_expression_coeffs=10,
         plotting_module='pyrender',
         use_face_contour=False):
    

    poses, trans, betas = read_gt(data_path)
    print("PROCESSED GROUNDTRUTH")

    num_betas = len(betas)
    model = create_model(model_folder, model_type, gender, use_face_contour, num_betas, num_expression_coeffs, ext)
    print("MODEL LOADED: ", model)

    for position in CLOSE_JOINTS.keys():
        timestamp = 1
        track_gen  = track_vertex_across_frames(model, gender, betas, poses, trans, vertex_id=None, position=position, frame_id=0)
        track_vertex = next(track_gen)
        print("TRACKING VERTEX FOUND: ", CLOSE_JOINTS[position])
        tracked_positions = np.empty((0, 3))
        tracked_rotations = np.empty((0, 4))
        timestamps = np.empty((0, 1))
        for vertex_t, vertex_R in track_vertex_across_frames(model, gender, betas, poses, trans, track_vertex, position):
            # visualize_vertex_rotation(vertices, model.faces, vertex_t, vertex_R)
            tracked_positions = np.vstack((tracked_positions, vertex_t))
            tracked_rotations = np.vstack((tracked_rotations, vertex_R))
            timestamps = np.vstack((timestamps, timestamp))
            timestamp += 1
            # import ipdb; ipdb.set_trace()
        # Save to .npy files
        # npy_path = os.path.join(os.path.dirname(data_path), os.path.splitext(os.path.basename(data_path))[0] + "_tracked_" + position + ".npz")
        # np.savez(npy_path, timestamps=timestamps, positions_xyz=tracked_positions, 
        # orientations_quat_wxyz=tracked_rotations)
        traj_ref = PoseTrajectory3D(
            positions_xyz=tracked_positions,
            orientations_quat_wxyz=tracked_rotations,
            timestamps=timestamps)
        npy_path = os.path.join(os.path.dirname(data_path), os.path.splitext(os.path.basename(data_path))[0] + "_tracked_" + position + ".txt")
        # file_interface.write_tum_trajectory_file(npy_path, traj_ref, confirm_overwrite=False)
        write_egosimreal_trajectory_file(file_path=npy_path, traj=traj_ref)
        print(f"VERTEX {position} TRAJECTORY saved at {npy_path}")

    for position in CLOSE_VERTICES.keys():
        timestamp = 1
        track_vertex = CLOSE_VERTICES[position]
        print("TRACKING VERTEX FOUND: ", CLOSE_VERTICES[position])
        tracked_positions = np.empty((0, 3))
        tracked_rotations = np.empty((0, 4))
        timestamps = np.empty((0, 1))
        for vertex_t, vertex_R in track_vertex_across_frames(model, gender, betas, poses, trans, track_vertex, position):
            tracked_positions = np.vstack((tracked_positions, vertex_t))
            tracked_rotations = np.vstack((tracked_rotations, vertex_R))
            timestamps = np.vstack((timestamps, timestamp))
            timestamp += 1
        # Save to .npy files
        # npy_path = os.path.join(os.path.dirname(data_path), os.path.splitext(os.path.basename(data_path))[0] + "_tracked_" + position + ".npz")
        # np.savez(npy_path, timestamps=timestamps, positions_xyz=tracked_positions, 
        # orientations_quat_wxyz=tracked_rotations)
        traj_ref = PoseTrajectory3D(
            positions_xyz=tracked_positions,
            orientations_quat_wxyz=tracked_rotations,
            timestamps=timestamps)
        npy_path = os.path.join(os.path.dirname(data_path), os.path.splitext(os.path.basename(data_path))[0] + "_tracked_" + position + ".txt")
        # file_interface.write_tum_trajectory_file(npy_path, traj_ref, confirm_overwrite=False)
        write_egosimreal_trajectory_file(file_path=npy_path, traj=traj_ref)
        print(f"VERTEX {position} TRAJECTORY saved at {npy_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SMPL-X Demo')

    parser.add_argument('--model-folder', default="models", 
                        required=False, type=str, help='The path to the model folder')
    parser.add_argument('--datapath', default="smplx_21866.npz", 
                    required=False, type=str, help='The path to SMPL-X ground truth')
    parser.add_argument('--model-type', default='smplx', type=str,
                        choices=['smpl', 'smplh', 'smplx', 'mano', 'flame'],
                        help='The type of model to load')
    parser.add_argument('--gender', type=str, default='neutral',
                        help='The gender of the model')
    parser.add_argument('--num-betas', default=10, type=int,
                        dest='num_betas',
                        help='Number of shape coefficients.')
    parser.add_argument('--num-expression-coeffs', default=10, type=int,
                        dest='num_expression_coeffs',
                        help='Number of expression coefficients.')
    parser.add_argument('--plotting-module', type=str, default='matplotlib',
                        dest='plotting_module',
                        choices=['pyrender', 'matplotlib', 'open3d'],
                        help='The module to use for plotting the result')
    parser.add_argument('--ext', type=str, default='npz',
                        help='Which extension to use for loading')
    parser.add_argument('--plot-joints', default=False,
                        type=lambda arg: arg.lower() in ['true', '1'],
                        help='The path to the model folder')
    parser.add_argument('--sample-shape', default=True,
                        dest='sample_shape',
                        type=lambda arg: arg.lower() in ['true', '1'],
                        help='Sample a random shape')
    parser.add_argument('--sample-expression', default=True,
                        dest='sample_expression',
                        type=lambda arg: arg.lower() in ['true', '1'],
                        help='Sample a random expression')
    parser.add_argument('--use-face-contour', default=False,
                        type=lambda arg: arg.lower() in ['true', '1'],
                        help='Compute the contour of the face')

    args = parser.parse_args()

    model_folder = osp.expanduser(osp.expandvars(args.model_folder))
    model_type = args.model_type
    plot_joints = args.plot_joints
    use_face_contour = args.use_face_contour
    gender = args.gender
    ext = args.ext
    plotting_module = args.plotting_module
    num_betas = args.num_betas
    num_expression_coeffs = args.num_expression_coeffs
    sample_shape = args.sample_shape
    sample_expression = args.sample_expression
    data_path = args.datapath

    main(model_folder, data_path, model_type, ext=ext,
         gender=gender, plot_joints=plot_joints,
         num_betas=num_betas,
         num_expression_coeffs=num_expression_coeffs,
         sample_shape=sample_shape,
         sample_expression=sample_expression,
         plotting_module=plotting_module,
         use_face_contour=use_face_contour)
