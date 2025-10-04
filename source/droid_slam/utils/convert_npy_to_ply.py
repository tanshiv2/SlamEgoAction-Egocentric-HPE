import numpy as np
import open3d as o3d
import os
import argparse

# Argument parser
parser = argparse.ArgumentParser(description="Convert .npy point cloud files to .ply format.")
parser.add_argument("--npy_dir", type=str, help="Directory containing .npy files")
parser.add_argument("--ply_dir", type=str, help="Directory to save .ply files")

args = parser.parse_args()

# Ensure the output directory exists
os.makedirs(args.ply_dir, exist_ok=True)

# Get all .npy files in the directory
npy_files = [f for f in os.listdir(args.npy_dir) if f.endswith(".npy")]

# Process each .npy file
for npy_file in npy_files:
    if npy_file == "tstamps.npy":
        continue
    npy_path = os.path.join(args.npy_dir, npy_file)
    ply_path = os.path.join(args.ply_dir, npy_file.replace(".npy", ".ply"))

    # Load NumPy point cloud
    points = np.load(npy_path)
    print("working on file: ", npy_file)

        # Ensure the points array has the correct shape (N, 3)
    if points.shape[1] != 3:
        # print(points[0])
        print(f"Warning: {npy_file} has {points.shape[1]} columns, only taking the first 3 columns.")
        points = points[:, :3]  # Take only the first 3 columns (x, y, z)
        # raise ValueError(f"Point cloud data should have 3 columns (x, y, z), found {points.shape[1]} columns.")

        # Check data type and convert to float32 if necessary
    if points.dtype != np.float32:
        points = points.astype(np.float32)


    # Convert to Open3D PointCloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # Save as .ply
    o3d.io.write_point_cloud(ply_path, pcd)
    print(f"Converted {npy_file} -> {ply_path}")

print("Conversion completed!")
