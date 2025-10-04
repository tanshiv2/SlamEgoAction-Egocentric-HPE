from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer
import numpy as np
from aitviewer.renderables.smpl import SMPLLayer
# from aitviewer.renderables.camera import OpenCVCamera
# from aitviewer.utils import aa2rot_numpy
import argparse
import os
from aitviewer.renderables.lines import Lines


CLOSE_JOINTS = {
    "Head": ["left_eye_brow3", "right_eye_brow3"],
    "Pelvis": ["pelvis"],
    "LeftHand": ["left_wrist"],
    "RightHand": ["right_wrist"],
    "RightKnee": ["right_knee"],
    "LeftKnee": ["left_knee"]
}

COLORS = {
    "Head": (1.0, 1.0, 1.0, 1.0),
    "Pelvis": (1.0, 0.0, 0.0, 1.0),
    "LeftHand": (0.0, 1.0, 1.0, 1.0),
    "RightHand": (0.0, 1.0, 0.0, 1.0),
    "RightKnee": (0.0, 0.0, 1.0, 1.0),
    "LeftKnee": (0.0, 0.0, 1.0, 1.0)
}

# ** Mouse Click Event Handler **
def on_mouse_click(x, y, button):
    """Find the closest vertex to the clicked screen position."""
    if button != 1:  # Left Click Only
        return
    
    # Convert click position from screen to world
    world_pos = v.get_ray_from_screen(x, y)
    
    # Find the closest vertex
    distances = np.linalg.norm(vertices - world_pos, axis=1)
    vertex_id = np.argmin(distances)  # Get closest vertex index
    
    # Print and visualize
    print(f"Clicked Vertex ID: {vertex_id}, Position: {vertices[vertex_id]}")
    
    # Optional: Add a sphere at the selected vertex for visualization
    v.scene.add_sphere(position=vertices[vertex_id], radius=0.01, color=(1, 0, 0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize a SMPL sequence with GT and predicted trajectory')
    parser.add_argument('--npz_file', required=False, type=str, default="smplx.npz", help='Path to the .npz file containing SMPL data')
    parser.add_argument('--gt_dir', required=False, type=str, default="data/ground_truth", help='Path to the .npz file containing SMPL data')
    parser.add_argument('--pred_dir', required=False, type=str, default="data/predictions", help='Path to the .npz file containing SMPL data')

    args = parser.parse_args()

    v = Viewer()

    data = np.load(args.npz_file, allow_pickle=True)
    poses = data["poses"]  # Shape (num_frames, 165)
    trans = data["trans"]  # Shape (num_frames, 3)
    betas = data["betas"]  # Shape (16,)
    gender = data["gender"].item()  # 'male', 'female', or 'neutral'

    for joint in CLOSE_JOINTS.keys():
        try:
            pred_npy_file = os.path.join(args.pred_dir, joint + "_2k", "pred_" + joint + ".npz")
            pred_traj = np.load(pred_npy_file)["positions_xyz"]
            pred_traj = pred_traj[:, [0, 2, 1]] * [1, 1, -1]  # Flip the y and z axes
            frames = pred_traj.shape[0]
            # print("Frames: ", frames)
            
            gt_npy_file = os.path.join(args.gt_dir, os.path.splitext(os.path.basename(args.npz_file))[0] + "_tracked_" + joint + ".npy")
            gt_traj = np.load(gt_npy_file, allow_pickle=True)
            gt_traj = gt_traj[:frames, [0, 2, 1]] * [1, 1, -1]
            # print("GT Traj shape: ", gt_traj.shape)
            offset = gt_traj[0, :] - pred_traj[0, :]
            print("Offset: ", offset)
            pred_traj += offset
            pred_traj = np.expand_dims(pred_traj, axis=0)
            gt_traj = np.expand_dims(gt_traj, axis=0)
            gt_traj_line = Lines(lines=gt_traj, name="GT trajectory", mode="line_strip", color=COLORS[joint],  r_tip=0.001, r_base=0.001)
            est_traj_line = Lines(lines=pred_traj, name="Estimated trajectory", mode="line_strip", color=COLORS[joint], r_tip=0.005, r_base=0.001)

            

            v.scene.add(gt_traj_line)
            v.scene.add(est_traj_line)
        except FileNotFoundError:
            print(f"File not found: {pred_npy_file}")
            continue



    smplx_layer = SMPLLayer(model_type='smplx', gender=gender)
    smplx_sequence = SMPLSequence(poses_body=poses[:frames, 3:66],
                            poses_root=poses[:frames, 0:3],
                            poses_left_hand=poses[:frames, 75:120],
                            poses_right_hand=poses[:frames, 120:],
                            smpl_layer=smplx_layer,
                            trans=trans[:frames],
                            betas=betas,
                            color=(0.0, 106 / 255, 139 / 255, 1.0),
                            name='Interpolated Ground truth sequence',
                            z_up=True)
    

    # Get mesh data
    vertices = smplx_sequence.vertices[0]  # Vertex positions
    faces = smplx_sequence.faces  # Mesh faces
    
    v.scene.add(smplx_sequence)
    # Bind the event to the viewer
    # v.register_mouse_callback(on_mouse_click)
    v.run()