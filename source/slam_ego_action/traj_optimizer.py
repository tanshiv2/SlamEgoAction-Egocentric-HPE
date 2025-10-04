import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from typing import Dict, Any, Optional, Tuple


class TrajectoryOptimizer:
    def __init__(self, smpl_model):
        """
        Initialize the TrajectoryOptimizer with a SMPL model instance.
        """
        self.smpl_model = smpl_model

    @staticmethod
    def compute_rigid_transform(
        A: np.ndarray, B: np.ndarray, weights: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Computes the best rigid transform (rotation, translation, scale) aligning A to B.
        Uses weighted or unweighted Procrustes analysis.
        """
        assert A.shape == B.shape

        if weights is None:
            weights = np.ones(A.shape[0])

        # Center points
        centroid_A = np.average(A, axis=0, weights=weights)
        centroid_B = np.average(B, axis=0, weights=weights)

        A_centered = A - centroid_A
        B_centered = B - centroid_B

        # Weighted covariance matrix
        W = np.diag(weights)
        covariance = A_centered.T @ W @ B_centered

        # SVD for rotation
        U, _, Vt = np.linalg.svd(covariance)
        R_opt = Vt.T @ U.T
        if np.linalg.det(R_opt) < 0:
            Vt[-1, :] *= -1
            R_opt = Vt.T @ U.T

        # Scale
        var_A = np.sum(weights * np.sum(A_centered ** 2, axis=1))
        scale = np.trace(R_opt @ covariance) / var_A

        # Translation
        t = centroid_B - scale * R_opt @ centroid_A

        return R_opt, t, scale

    def align_trajectories(
        self, source: np.ndarray, target: np.ndarray, weights: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Aligns source trajectory to target using similarity transform.
        """
        R_opt, t_opt, s_opt = self.compute_rigid_transform(source, target, weights)
        aligned = s_opt * (source @ R_opt.T) + t_opt

        return {
            'rotation_matrix': R_opt,
            'translation': t_opt,
            'scale': s_opt,
            'aligned_trajectory': aligned
        }

    @staticmethod
    def smpl_objective(params: np.ndarray, target_joints: np.ndarray, smpl_model) -> float:
        """Objective function for SMPL fitting using joint distances."""
        quat_xyzw = params[:4] / np.linalg.norm(params[:4])
        body_pose = params[4:-1]
        scale = params[-1]

        smpl_model.global_orient = R.from_quat(quat_xyzw).as_rotvec()
        smpl_model.body_pose = body_pose

        smpl_joints = scale * smpl_model.get_joints()
        return np.mean(np.linalg.norm(smpl_joints - target_joints, axis=1))

    def fit_smpl_to_joints(
        self,
        target_joints: np.ndarray,
        init_global_orient_wxyz: Optional[np.ndarray] = None,
        init_body_pose: Optional[np.ndarray] = None,
        init_scale: float = 1.0,
        verbose: bool = False
    ) -> Dict[str, Any]:
        """Refines SMPL model parameters to fit target joints."""
        init_global_orient_wxyz = init_global_orient_wxyz or np.array([1, 0, 0, 0])
        init_global_orient_xyzw = np.concatenate([init_global_orient_wxyz[1:], init_global_orient_wxyz[:1]])
        init_body_pose = init_body_pose or np.zeros(69)

        init_params = np.concatenate([init_global_orient_xyzw, init_body_pose, [init_scale]])
        init_params[:4] /= np.linalg.norm(init_params[:4])

        result = minimize(
            self.smpl_objective,
            init_params,
            args=(target_joints, self.smpl_model),
            method='Powell',
            options={'maxiter': 500, 'disp': verbose}
        )

        if not result.success and verbose:
            print(f"SMPL fitting did not converge: {result.message}")

        opt_quat_xyzw = result.x[:4] / np.linalg.norm(result.x[:4])
        opt_body_pose = result.x[4:-1]
        opt_scale = result.x[-1]

        self.smpl_model.global_orient = R.from_quat(opt_quat_xyzw).as_rotvec()
        self.smpl_model.body_pose = opt_body_pose

        return {
            'global_orient_quat_xyzw': opt_quat_xyzw,
            'body_pose': opt_body_pose,
            'scale': opt_scale,
            'result': result
        }

    def optimize_full_pipeline(
        self,
        slam_trajectory: np.ndarray,
        motion_capture_joints: np.ndarray,
        slam_weights: Optional[np.ndarray] = None,
        verbose: bool = False
    ) -> Dict[str, Any]:
        """
        Executes full pipeline:
        1. Align SLAM trajectory to motion capture joints.
        2. Fit SMPL to aligned joints.
        """
        # 1. Align trajectories
        alignment = self.align_trajectories(slam_trajectory, motion_capture_joints, slam_weights)

        # 2. Fit SMPL to aligned trajectory
        result_smpl = self.fit_smpl_to_joints(
            alignment['aligned_trajectory'], 
            verbose=verbose
        )

        return {
            'trajectory_alignment': alignment,
            'smpl_fitting': result_smpl
        }
