from evo.core.trajectory import PosePath3D, PoseTrajectory3D
import numpy as np
from evo.tools._typing import PathStr, PathStrHandle
from pathlib import Path
from evo import EvoException


class FileInterfaceException(EvoException):
    pass

def write_egosimreal_trajectory_file(file_path: PathStrHandle, traj: PoseTrajectory3D) -> None:
    """
    :param file_path: desired text file for trajectory (string or handle)
    :param traj: trajectory.PoseTrajectory3D
    :param confirm_overwrite: whether to require user interaction
           to overwrite existing files
    """
    if not isinstance(traj, PoseTrajectory3D):
        raise FileInterfaceException(
            "trajectory must be a PoseTrajectory3D object")
    stamps = traj.timestamps
    xyz = traj.positions_xyz
    # shift -1 column -> w in back column
    # quat = np.roll(traj.orientations_quat_wxyz, -1, axis=1)
    quat = traj.orientations_quat_wxyz
    mat = np.column_stack((stamps, xyz, quat))
    np.savetxt(file_path, mat, delimiter=" ")


def read_npz(file_path):
    # Load the .npz file
    npz_file = np.load('data_dir/subject001/s1/smplx.npz')
    