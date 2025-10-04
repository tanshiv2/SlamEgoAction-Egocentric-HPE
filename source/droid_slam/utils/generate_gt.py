import numpy as np
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath", default="egosimreal/subject001/s1", required=False)
    parser.add_argument("--position", required=True)
    parser.add_argument("--frames", required=True)
    # Load the numpy file (replace 'your_file.npy' with the actual file path)
    args = parser.parse_args()
    frames = int(args.frames)
    data = np.load(f"{args.datapath}/smplx_21866_tracked_{args.position}.npz")
    positions = data["positions_xyz"][:frames]
    quaternions = data["orientations_quat_wxyz"][:frames]
    # timestamps = data["timestamps"]
    # print(positions)

    # Generate timestamps based on frame numbers
    # num_frames = positions.shape[0]
    # num_frames = 2000
    timestamps = np.arange(1.0,frames+1, dtype=np.float64)  # Frame numbers as timestamps

    # Combine everything into a single array
    data = np.hstack((timestamps[:, None], positions, quaternions))

    # Define the header
    header = "#timestamp [ns] p_RS_R_x [m] p_RS_R_y [m] p_RS_R_z [m] q_RS_w [] q_RS_x [] q_RS_y [] q_RS_z []"

    # Save to a text file
    filename = f"{args.datapath}/smplx_21866_tracked_{args.position}.txt"
    np.savetxt(filename, data, fmt="%.10f", header=header, comments='')

    print(f"Ground truth for {args.position} saved as {filename}")
