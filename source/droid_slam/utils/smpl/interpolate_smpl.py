from scipy.interpolate import interp1d
import numpy as np
import argparse
import os

def interpolate_mocap_poses(mocap_poses, mocap_fps=59, camera_fps=30, num_camera_frames=None):
    num_mocap_frames = len(mocap_poses)
    if num_camera_frames is None:
        num_camera_frames = int(num_mocap_frames * (camera_fps / mocap_fps))

    # Mocap time vector
    mocap_times = np.linspace(0, num_mocap_frames / mocap_fps, num_mocap_frames)

    # Camera time vector
    camera_times = np.linspace(0, num_mocap_frames / mocap_fps, num_camera_frames)

    # Interpolate each joint's position
    interpolated_poses = []
    for joint in range(mocap_poses.shape[1]):  # Loop over all joints
        interp_func = interp1d(mocap_times, mocap_poses[:, joint], kind='linear', fill_value="extrapolate")
        interpolated_poses.append(interp_func(camera_times))

    return np.array(interpolated_poses).T, num_camera_frames  # Transpose to match original shape


def interpolate_mocap_poses_5s(mocap_poses, mocap_fps=59, camera_fps=29.97, num_camera_frames=None):
    num_mocap_frames = len(mocap_poses)
    
    if num_camera_frames is None:
        # num_camera_frames = int(num_mocap_frames * (camera_fps / mocap_fps))
        num_camera_frames = 150

    # Mocap time vector
    mocap_times = np.linspace(0, num_mocap_frames / mocap_fps, num_mocap_frames, endpoint=False)

    # Camera time vector
    camera_times = np.linspace(0, num_mocap_frames / mocap_fps, num_camera_frames, endpoint=False)
    print(mocap_times, camera_times)

    # Interpolate each joint's position
    interpolated_poses = []
    for joint in range(mocap_poses.shape[1]):  # Loop over joints
        interp_func = interp1d(mocap_times, mocap_poses[:, joint], kind='linear', fill_value="extrapolate")
        interpolated_poses.append(interp_func(camera_times))

    return np.array(interpolated_poses).T, num_camera_frames


# === Loop through 5-second segments ===
def process_mocap_in_segments(mocap_poses, segment_seconds=5, mocap_fps=59, camera_fps=29.97):
    segment_len = segment_seconds * mocap_fps  # e.g., 295 frames
    print(segment_len)
    num_frames = mocap_poses.shape[0]
    
    all_interpolated = []
    
    for start in range(0, num_frames, segment_len):
        end = start + segment_len
        print(start, end)
        if end > num_frames:
            break  # optionally skip the last incomplete segment

        segment = mocap_poses[start:end]
        interpolated, _ = interpolate_mocap_poses_5s(segment, mocap_fps=mocap_fps, camera_fps=camera_fps)
        all_interpolated.append(interpolated)

    return np.concatenate(all_interpolated, axis=0) # final interpolated output


if __name__ == "__main__":
    # Create ArgumentParser object
    parser = argparse.ArgumentParser(description="Example script for parsing arguments")

    parser.add_argument("--datapath", type=str, required=False, help="Path to smplx folder", default="data_dir/egosimreal/subject001/s1/")
    parser.add_argument("--frames", type=int, required=False, default=None, help="Enable verbose mode")
    args = parser.parse_args()
    
    smpl_data = np.load(os.path.join(args.datapath, "smplx.npz"))
    poses = smpl_data["poses"]
    trans = smpl_data["trans"]
    betas = smpl_data["betas"]
    gender = smpl_data["gender"]
    mocap_framerate = smpl_data["mocap_framerate"]

    interpolated_poses= process_mocap_in_segments(poses)
    interpolated_trans= process_mocap_in_segments(trans)

    print(interpolated_poses.shape)
    output_file = "smplx_{0}.npz".format("000")


    # interpolated_poses, num_camera_frames = interpolate_mocap_poses(poses, num_camera_frames=args.frames)
    # interpolated_trans, num_camera_frames = interpolate_mocap_poses(trans, num_camera_frames=args.frames)

    # output_file = "smplx_{0}.npz".format(num_camera_frames)
    np.savez(file=os.path.join(args.datapath, output_file), poses=interpolated_poses,
            trans=interpolated_trans, betas=betas, gender=gender, mocap_framerate=mocap_framerate)
    print("SMPLX output file of shape ", interpolated_poses.shape, " saved to ", output_file)

