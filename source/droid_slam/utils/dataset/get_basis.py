import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
import evo
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface

ref = np.load("data_dir/egosimreal/subject001/s1/smplx_21866_tracked_Pelvis.npz")
est = np.load("reconstructions/Pelvis_2k/pred_Pelvis.npz")
traj_ref = file_interface.read_tum_trajectory_file("data_dir/egosimreal/subject001/s1/smplx_21866_tracked_Pelvis.txt")
traj_est =  PoseTrajectory3D(
        positions_xyz=est["positions_xyz"],
        orientations_quat_wxyz=est["orientations_quat_wxyz"],
        timestamps=np.array(est["timestamps"]))


print(ref["orientations_quat_wxyz"])
ref_pose = R.from_quat(np.roll(ref["orientations_quat_wxyz"], shift=-1)).as_matrix()
est_pose = R.from_quat(est["orientations_quat_wxyz"]).as_matrix()
traj_ref.orientations_quat_xyz = np.roll(traj_ref.orientations_quat_wxyz, -1, axis=1)
traj_ref = R.from_quat(traj_ref.orientations_quat_wxyz).as_matrix()

# Extract basis vectors for all frames
x_axes = ref_pose[:, :, 0]  # (3000, 3) → X-axis for each quaternion
y_axes = ref_pose[:, :, 1]  # (3000, 3) → Y-axis for each quaternion
z_axes = ref_pose[:, :, 2]  # (3000, 3) → Z-axis for each quaternion

print("First quaternion's X-axis basis vector:", x_axes[0])
print("First quaternion's Y-axis basis vector:", y_axes[0])
print("First quaternion's Z-axis basis vector:", z_axes[0])

expected_x = np.array([1, 0, 0])  # Change this to your expected X-axis
expected_y = np.array([0, 1, 0])  # Change this to your expected Y-axis
expected_z = np.array([0, 0, 1])  # Change this to your expected Z-axis

alignment_x = np.einsum('ij,j->i', x_axes, expected_x)  # Dot product for all X-axes
alignment_y = np.einsum('ij,j->i', y_axes, expected_y)  # Dot product for all Y-axes
alignment_z = np.einsum('ij,j->i', z_axes, expected_z)  # Dot product for all Z-axes

print("Average alignment with expected X-axis:", np.mean(alignment_x))
print("Average alignment with expected Y-axis:", np.mean(alignment_y))
print("Average alignment with expected Z-axis:", np.mean(alignment_z))


rotation = ref_pose[0, :3, :3] * est_pose[0, :3, :3].T
print("rotation comparison: ", rotation)

r_t = ref_pose[0] * est_pose[0].T
print('rotation with translation: ', r_t)


print(ref["positions_xyz"])


# Extract rotated basis vectors
# x_axis = ref_pose[0, :, 0]  # First column → X-axis after rotation
# y_axis = ref_pose[0, :, 1]  # Second column → Y-axis after rotation
# z_axis = ref_pose[0, :, 2]  # Third column → Z-axis after rotation

# # Plot the coordinate system
# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')

# # Plot original basis (black)
# ax.quiver(0, 0, 0, 1, 0, 0, color='r', linestyle='dotted', label='Original X')
# ax.quiver(0, 0, 0, 0, 1, 0, color='g', linestyle='dotted', label='Original Y')
# ax.quiver(0, 0, 0, 0, 0, 1, color='b', linestyle='dotted', label='Original Z')

# # Plot rotated basis (RGB)
# ax.quiver(0, 0, 0, *x_axis, color='r', label='Rotated X')
# ax.quiver(0, 0, 0, *y_axis, color='g', label='Rotated Y')
# ax.quiver(0, 0, 0, *z_axis, color='b', label='Rotated Z')

# # Labels and Limits
# ax.set_xlim([-1, 1])
# ax.set_ylim([-1, 1])
# ax.set_zlim([-1, 1])
# ax.set_xlabel("X")
# ax.set_ylabel("Y")
# ax.set_zlabel("Z")
# ax.set_title("First Frame Rotation")
# plt.legend()
# plt.show()


# Define the transformation matrix (x, z, -y)
T = np.array([
    [0,  1,  0],
    [-1,  0,  0],
    [0, 0,  1]
])

# Apply the transformation
ref_pose = T @ ref_pose  # Apply the axis transformation


# Extract rotated basis vectors
x_axis = ref_pose[0, :, 0]  # First column → X-axis after rotation
y_axis = ref_pose[0, :, 1]  # Second column → Y-axis after rotation
z_axis = ref_pose[0, :, 2]  # Third column → Z-axis after rotation

# Plot the coordinate system
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plot original basis (black)
ax.quiver(0, 0, 0, 1, 0, 0, color='r', linestyle='dotted', label='Original X')
ax.quiver(0, 0, 0, 0, 1, 0, color='g', linestyle='dotted', label='Original Y')
ax.quiver(0, 0, 0, 0, 0, 1, color='b', linestyle='dotted', label='Original Z')


# Plot rotated basis (RGB)
ax.quiver(0, 0, 0, *x_axis, color='r', label='Rotated X')
ax.quiver(0, 0, 0, *y_axis, color='g', label='Rotated Y')
ax.quiver(0, 0, 0, *z_axis, color='b', label='Rotated Z')

# Labels and Limits
ax.set_xlim([-1, 1])
ax.set_ylim([-1, 1])
ax.set_zlim([-1, 1])
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("First Frame Rotation")
plt.legend()
plt.show()



# Extract rotated basis vectors
x_axis = est_pose[0, :, 0]  # First column → X-axis after rotation
y_axis = est_pose[0, :, 1]  # Second column → Y-axis after rotation
z_axis = est_pose[0, :, 2]  # Third column → Z-axis after rotation

# Plot the coordinate system
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plot original basis (black)
ax.quiver(0, 0, 0, 1, 0, 0, color='r', linestyle='dotted', label='Original X')
ax.quiver(0, 0, 0, 0, 1, 0, color='g', linestyle='dotted', label='Original Y')
ax.quiver(0, 0, 0, 0, 0, 1, color='b', linestyle='dotted', label='Original Z')

# Plot rotated basis (RGB)
ax.quiver(0, 0, 0, *x_axis, color='r', label='Rotated X')
ax.quiver(0, 0, 0, *y_axis, color='g', label='Rotated Y')
ax.quiver(0, 0, 0, *z_axis, color='b', label='Rotated Z')

# Labels and Limits
ax.set_xlim([-1, 1])
ax.set_ylim([-1, 1])
ax.set_zlim([-1, 1])
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("First Frame Rotation")
plt.legend()
plt.show()