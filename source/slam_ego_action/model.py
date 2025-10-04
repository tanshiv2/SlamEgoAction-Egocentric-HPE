
import sys
# sys.path.append('source')
# Adds the 'source' directory to the Python path
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import pickle
from typing import Any, Callable

# import lightning
import torch
from torch.utils.data import DataLoader
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, List
from torch.utils.data import DataLoader
import logging
from tqdm import tqdm
from droid_slam.utils.smpl.track_vertex import track_vertex_across_frames, get_closest_vertex
import numpy as np
import matplotlib.pyplot as plt

from egoaction.dataloading.dataset import BabelDataset
import dataclasses
import os

# import lightning.pytorch as pl
import torch
import tyro
import wandb
import yaml
# from pytorch_lightning.loggers.wandb import WandbLogger
# from torchvision import transforms as T
# from aitviewer.configuration import CONFIG as C


from egoaction.config.eval_config import EvalConfig
# from egoaction.config.train_config import TrainConfig
# from egoaction.dataloading.data_module import BabelDataModule
# from egoaction.tubevit.model import TubeViTLightningModule
import random
import time
import traceback
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable, List, Union, Tuple, Sequence, Literal, Dict, Optional
from slam_ego_action.dataset.SlamEgoActionDataset import SlamEgoActionDataset
from slam_ego_action.utils.smpl_utils import *

from slam_ego_action.utils.vis import plot_traj, plot_rot, plot_root_orient, plot_yaw, plot_rotation, plot_rotvecs, plot_basis
# import lightning.pytorch as pl
import numpy as np
import torch
# import wandb
from aitviewer.headless import HeadlessRenderer
from aitviewer.models.smpl import SMPLLayer
from smplx import SMPLX
from smplx.joint_names import JOINT_NAMES as SMPLX_JOINT_NAMES
from torch import Tensor, nn, optim
from torch.nn import functional as F
# from torchmetrics import ConfusionMatrix
# from torchmetrics.functional import accuracy, f1_score
# from torchvision.models.vision_transformer import EncoderBlock
from typing_extensions import OrderedDict

# from egoaction.config.base_config import PrintableConfig
# from egoaction.dataloading.dataset import animate_joints
# from egoaction.tubevit.class_balanced_loss import CB_loss
# from egoaction.tubevit.positional_encoding import get_1d_sincos_pos_embed_from_grid, get_3d_sincos_pos_embed
from egoaction.utils.metrics import get_plotly_confusion_figure, LABEL_TO_NAME_BABEL, top_k_accuracy, compute_pa_mpjpe
# from egoaction.utils.plotting import visualize_mesh_error, render_smpl_sequences, visualize_single_mesh
from egoaction.utils.rotations import angle_between, radian_to_degree
from egoaction.utils.utils_transfom import sixd2aa, calculate_relative_poses_and_orientations, aa2matrot, matrot2sixd
#     batch_rigid_transform_rel, sixd2matrot, matrot2aa
from egoaction.utils.utils_transfom import sixd2aa, calculate_relative_poses_and_orientations, aa2matrot, matrot2sixd, \
    batch_rigid_transform_rel, sixd2matrot, matrot2aa
from evaluation_scripts.validate_egoreal import plot_traj_2

BODY_JOINT_ANGLES_SMPLX = 21
BODY_JOINTS_SMPLX = BODY_JOINT_ANGLES_SMPLX + 1



class SlamEgoAction():
    def __init__(self, stage, config, args=None):
        super().__init__()
        self.config = config
        self.num_predict_joint_angles: int = 21
        self.video_shape = 50
        self.batch_size = 1
        self.subsample_factor = 3
        # self.device = "cuda:0"
        self.device = "cpu"
        self.smplx_model_path = Path("smplx/data/models")
        self.FPS = 30 / self.subsample_factor
        self.test_metrics_acc = defaultdict(list)
        log_dir = 'logs'
        self.nan_counter = 0
        self.args = args if args else None
        # self.logger = self.setup_local_logger(log_dir)


        if (self.smplx_model_path / "smplx").exists():
            self.smplx_model_path = self.smplx_model_path / "smplx"

        self.body_model_female = SMPLX(str(self.smplx_model_path / "SMPLX_FEMALE.npz"),
                                       batch_size=1 * self.video_shape,
                                       gender='female',
                                       num_betas=16,
                                       num_expression_coeffs=10,
                                       create_transl=False
                                       ).to(self.device)
        self.body_model_male = SMPLX(str(self.smplx_model_path / "SMPLX_MALE.npz"),
                                     batch_size=1 * self.video_shape,
                                     gender='male',
                                     num_betas=16,
                                     num_expression_coeffs=10,
                                     create_transl=False
                                     ).to(self.device)
    
    def print_batch_info(self, batch):
        print(f"batch['slam_pred']['positions_xyz'] shape: {batch['slam_pred']['positions_xyz'].shape}")


    def get_offset(self, smpl_file):
        gt_path = Path("gt_path") / Path(*smpl_file.parts[-4:-1]) / "fixed_smplx.npz"
        betas, gender = self.read_gt(gt_path)
        smplx_angles_aa_ = torch.Tensor(np.load(smpl_file)["joint_angles_aa"]).view(self.video_shape, self.num_predict_joint_angles * 3).to(self.device)  # T x (J*3)
        # pad to be T x (BODY_JOINTS_SMPLX * 3)
        # pad_right = (BODY_JOINT_ANGLES_SMPLX - self.num_predict_joint_angles) * 3
        # padded_smplx_angles = F.pad(smplx_angles_aa_, (0, pad_right))
        t_pose_angles = torch.zeros(self.video_shape, BODY_JOINT_ANGLES_SMPLX * 3, device="cpu")  # [N, 69] for 23 joint
        # print(t_pose_angles)
        body_params = {
            'body_pose': t_pose_angles,
            'betas': torch.Tensor(betas).repeat(self.video_shape, 1),
        }

        if gender == "female":
            body_model = self.body_model_female
        else:
            body_model = self.body_model_male
        
        pose = body_model(return_verts=True, return_shaped=True,
                        use_only_num_joints=self.num_predict_joint_angles + 1, **body_params)
                
        vertices = pose.vertices.detach().cpu().numpy().squeeze()
        joints = pose.joints.detach().cpu().numpy().squeeze()

        closest_vertex = get_closest_vertex(vertices[0], joints[0], body_model, "Pelvis")
        # print("Pelvis:", joints[0][0])
        # print("Head:", vertices[0][411])
        # print("Diff:", vertices[0][411] - joints[0][0])

        pelvis_joint = joints[0][0]
        return vertices[0][closest_vertex] - pelvis_joint

    
    def read_gt(self, data_path):
        # Load SMPL-X data
        data = np.load(data_path, allow_pickle=True)

        # Extract key parameters
        betas = data["betas"]  # Shape (16,)
        gender = data["gender"].item()  # 'male', 'female', or 'neutral'

        return betas, gender

    
    def fit_plane_and_center(self,points):
        # points: (N=20, 3) - vertices for one frame
        centroid = points.mean(dim=0)  # (3,)
        centered_points = points - centroid
        cov = centered_points.t() @ centered_points  # (3, 3)
        U, S, V = torch.svd(cov)
        normal = U[:, -1]  # last singular vector = plane 

        x_axis = U[:, 0]
        y_axis = U[:, 1]
        z_axis = U[:, 2]  # same as `normal`

        # Rotation matrix: each column is one local axis in world space
        rot = torch.stack([x_axis, y_axis, z_axis], dim=1)  # (3, 3)
        rot = rot.detach().cpu().numpy()

        R_flip = np.diag([1, -1, -1])
        R_fixed = rot @ R_flip
        rotvec = R.from_matrix(R_fixed).as_rotvec()
        

        # Convert to rotation vector (axis-angle)
        # rotvec = R.from_matrix(rot.detach().cpu().numpy()).as_rotvec()
        rotvec = torch.tensor(rotvec, dtype=torch.float32, device=points.device)

        return centroid, normal, rotvec



    def get_mesh(self, joint_angles, trans, root_orient, smpl_file):
        bs = joint_angles.shape[0]
        smplx_angles_aa = torch.Tensor(joint_angles).view(bs, self.video_shape,
                                        self.num_predict_joint_angles * 3).to(self.device)  # T x (J*3)
        
        # pad to be T x (BODY_JOINTS_SMPLX * 3)
        pad_right = (BODY_JOINT_ANGLES_SMPLX - self.num_predict_joint_angles) * 3
        padded_smplx_angles = F.pad(smplx_angles_aa, (0, pad_right))
        

        # joint_position_hat = self.smpl_to_joint_pos(padded_smplx_angles, batch["betas"][j], batch["gender"][j].item())

        # bs = smplx_angles_aa.shape[0]
        N = 20
        joint_positions_global = torch.zeros(bs, self.video_shape,
                                             self.num_predict_joint_angles + 1, 3,
                                             device=self.device)
        
        closest_vertices = torch.zeros(bs, self.video_shape, N, 3,
                                             device=self.device)
        
        pelvis_t = torch.zeros(bs, self.video_shape, 3, device=self.device)

        # Now compute centers and normals for closest vertices per frame
        centers = torch.zeros(bs, self.video_shape, 3, device=self.device)
        normals = torch.zeros(bs, self.video_shape, 3, device=self.device)
        rotvecs = torch.zeros(bs, self.video_shape, 3, device=self.device)
        
        # print(gender.shape)
        gt_path = Path("gt_path") / Path(*smpl_file.parts[-4:-1]) / "fixed_smplx.npz"

        betas, gender = self.read_gt(gt_path)
        if gender == "male":
            gender_id = 0
        elif gender == "female":
            gender_id = 1
        else:
            gender_id = 2
        gender = torch.full((bs,), gender_id, dtype=torch.float32)
        # betas = torch.Tensor(betas).repeat(bs, 1)
        betas = torch.tensor(betas, dtype=torch.float32).unsqueeze(0)

        for i in range(bs):
            kwargs = {}
            if trans is not None:
                kwargs["translation"] = trans[i]

            if root_orient is not None:
                kwargs["orientation"] = root_orient[i]

            joint_positions_global[i], vertices = self.smpl_to_joint_pos(
                smplx_angles=smplx_angles_aa[i],
                gender=gender_id,
                betas=betas,
                return_verts=True,
                **kwargs
            )

            pelvis_pos = joint_positions_global[i][:, 0, :]  # (T, 3)
            # import ipdb; ipdb.set_trace()
            pelvis_t[i] = pelvis_pos
            # vertices: (T, V, 3)
            # pelvis_pos: (T, 3)

            if i == 0:
                first_frame_vertices = vertices[0]         # (V, 3)
                first_frame_pelvis = pelvis_pos[0]         # (3,)

                # Compute Euclidean distances to pelvis
                dists = torch.norm(first_frame_vertices - first_frame_pelvis, dim=1)  # (V,)

                # Get indices of N closest vertices (e.g., 20)
                # N = 20
                closest_indices = torch.topk(dists, k=N, largest=False).indices  # (N,)
                # closest_vertices = first_frame_vertices[closest_indices]
                
                # plot_3d_verts(first_frame_vertices, closest_vertices)
                # return closest_vertices

            closest_vertices[i] = vertices[:, closest_indices, :]

            for t in range(self.video_shape):
                c, n, rotvec = self.fit_plane_and_center(closest_vertices[i, t])
                centers[i, t] = c
                normals[i, t] = n
                rotvecs[i, t] = rotvec

            # import ipdb; ipdb.set_trace()
            from evaluation_scripts.randomwork import plot_3d_verts
            # plot_3d_verts(first_frame_vertices, trans[i][0], closest_vertices[i][0], centers[i][0], normals[i][0], rotvecs[i][0])

        return closest_vertices.detach().cpu().numpy(), pelvis_t.detach().cpu().numpy(), centers.detach().cpu().numpy(), normals.detach().cpu().numpy(), rotvecs.detach().cpu().numpy()
        
    def optim_dataloader(self, path=None):
        self.optim_dataset = SlamEgoActionDataset(smpl_pred_dir=self.smpl_pred_dir, slam_pred_dir=self.slam_pred_dir, smpl_gt_dir=self.smpl_gt_dir)
        if self.optim_dataset.use_slam_batches == True:
            droid_batch_size = 1800
            self.optim_dataset.batch_size = int(droid_batch_size / self.optim_dataset.segment_len)
        else:
            self.optim_dataset.batch_size = 10
        return DataLoader(self.optim_dataset, batch_size=self.optim_dataset.batch_size, shuffle=False, drop_last=False)


    def optim_step(self, smpl_pred_dir, slam_pred_dir, smpl_gt_dir=None):
        self.smpl_pred_dir = smpl_pred_dir
        self.slam_pred_dir = slam_pred_dir
        self.smpl_gt_dir = smpl_gt_dir
        print("SMPL pred dir:", self.smpl_pred_dir)

        print(f"SMPL GT dir is : {self.smpl_gt_dir}")

        trans_key = "trans" if self.smpl_gt_dir else "translation"
        root_key = "root_orient" if self.smpl_gt_dir else "root_ori_aa"
        angles_key = "poses" if self.smpl_gt_dir else "joint_angles_aa"
        # self.t_offset = [0, 0.15, 0.2]
        optim_loader = self.optim_dataloader()
        # import ipdb; ipdb.set_trace()
        self.t_offset = self.get_offset(self.optim_dataset.smpl_pred_files[0])
        print(self.t_offset)

        valid_scales = []
        valid_rotations = []
        valid_errors = []
        for index, batch in enumerate(optim_loader):
            pred_batch = batch["smpl_gt"] if self.smpl_gt_dir else batch["smpl_pred"]
            slam_xyz = batch["slam_pred"]["positions_xyz"]       # (B, T, 3)
            # slam_xyz, offsets = align_smpl_to_ground_batched(slam_xyz)
            slam_xyz = slam_xyz.numpy()
            slam_aa = batch["slam_pred"]["orientations_quat_wxyz"].numpy()        # (B, T, 3) - axis-angle
            B = len(pred_batch)
            smpl_rot_0 = pred_batch[root_key][0][0]
            smpl_trans_0 = pred_batch[trans_key][0]
            break

        # # if self.args.correct_rot:
        # import ipdb; ipdb.set_trace()
        # print(self.optim_dataset.slam_pred["orientations_quat_wxyz"] )
        # plot_traj(self.optim_dataset.slam_pred["positions_xyz"], "slam_raw")



        # self.optim_dataset.slam_pred["positions_xyz"] = self.optim_dataset.align_coordinates(self.optim_dataset.slam_pred["positions_xyz"])
        # self.optim_dataset.slam_pred["orientations_quat_wxyz"] = self.optim_dataset.align_coordinates(self.optim_dataset.slam_pred["orientations_quat_wxyz"])
        # self.optim_dataset.slam_pred["positions_xyz"], self.optim_dataset.slam_pred["orientations_quat_wxyz"] = align_smpl_to_ground(self.optim_dataset.slam_pred["positions_xyz"], self.optim_dataset.slam_pred["orientations_quat_wxyz"])

        # plot_rotation(smpl_rot_0.numpy(), self.optim_dataset.slam_pred["orientations_quat_wxyz"][0], self.optim_dataset.slam_pred["positions_xyz"], smpl_trans_0)
        # slam_rotvecs = self.optim_dataset.slam_pred["orientations_quat_wxyz"][:, [1, 2, 3, 0]]
        # slam_rotvecs = R.from_quat(slam_rotvecs).as_rotvec()
        # plot_xyz(slam_rotvecs[6200:6250])


        self.optim_dataset.slam_pred["orientations_quat_wxyz"], self.optim_dataset.slam_pred["positions_xyz"] =\
         self.optim_dataset.align_coordinates(self.optim_dataset.slam_pred["orientations_quat_wxyz"], self.optim_dataset.slam_pred["positions_xyz"] )

        # uncomment to plot first frame rotations and trajectories
        # plot_rotation(smpl_rot_0.numpy(), self.optim_dataset.slam_pred["orientations_quat_wxyz"][0], self.optim_dataset.slam_pred["positions_xyz"], smpl_trans_0)
        # plot_yaw(smpl_rot_0, self.optim_dataset.slam_pred["orientations_quat_wxyz"][0], self.optim_dataset.slam_pred["positions_xyz"])
        # plot_basis()


        self.optim_dataset.slam_pred["positions_xyz"], self.optim_dataset.slam_pred["orientations_quat_wxyz"] = align_smpl_to_ground(self.optim_dataset.slam_pred["positions_xyz"], self.optim_dataset.slam_pred["orientations_quat_wxyz"])


        for index, batch in enumerate(optim_loader):
            pred_batch = batch["smpl_gt"] if self.smpl_gt_dir else batch["smpl_pred"]
            # slam_xyz = batch["slam_pred"]["positions_xyz"]       # (B, T, 3)
            # # slam_xyz, offsets = align_smpl_to_ground_batched(slam_xyz)
            # slam_xyz = slam_xyz.numpy()
            # slam_aa = batch["slam_pred"]["orientations_quat_wxyz"].numpy()        # (B, T, 3) - axis-angle
            # B = len(pred_batch)
            # smpl_rot_0 = pred_batch[root_key][0][0]
            # for i in range(B):
            #     plot_root_orient(pred_batch[root_key][i], pred_batch[trans_key][i], slam_aa[i], slam_xyz[i])
            # break
            break



        # plot_rotation(smpl_rot_0.numpy(), self.optim_dataset.slam_pred["orientations_quat_wxyz"][0], self.optim_dataset.slam_pred["positions_xyz"])


        
        # else:
        #     self.optim_dataset.slam_pred["positions_xyz"] = self.optim_dataset.align_coordinates(self.optim_dataset.slam_pred["positions_xyz"])
        #     self.optim_dataset.slam_pred["positions_xyz"], _ = align_smpl_to_ground(self.optim_dataset.slam_pred["positions_xyz"])

        slam_rot_0 = self.optim_dataset.slam_pred["orientations_quat_wxyz"][0]
        t_global_orient = np.array([
            [1, 0, 0],
            [0, 0, -1],
            [0, 1, 0]
        ])
        #TODO: change this
        t_global_orient = R.from_rotvec(smpl_rot_0).as_matrix()
        R_offset = R.from_matrix(t_global_orient) * R.from_rotvec(slam_rot_0).inv()
        # import ipdb; ipdb.set_trace()

        slam_trajs_all = []
        smpl_trajs_all = []
        slam_rots_all = []
        smpl_rots_all = []

        do_global = True

        for index, batch in enumerate(optim_loader):
            
            pred_batch = batch["smpl_gt"] if self.smpl_gt_dir is not None else batch["smpl_pred"]
            
            closest_vertices, pelvis_t, centers, normals, rots = self.get_mesh(pred_batch[angles_key], pred_batch[trans_key], pred_batch[root_key], self.optim_dataset.smpl_pred_files[0])
            # import ipdb; ipdb.set_trace()
            # batch["slam_pred"]["positions_xyz"] = self.optim_dataset.align_coordinates(batch["slam_pred"]["positions_xyz"])
            # print(batch["slam_pred"]["positions_xyz"])
            # batch["slam_pred"]["positions_xyz"], batch["slam_pred"]["orientations_quat_wxyz"] = align_smpl_to_ground(batch["slam_pred"]["positions_xyz"], batch["slam_pred"]["orientations_quat_wxyz"])
            # print(batch["smpl_pred"]["translation"].shape)
            # plot_traj(batch["smpl_pred"]["translation"][0])
            # plot_traj(batch["slam_pred"]["positions_xyz"][0])
            # import ipdb; ipdb.set_trace()
            # print(pred_batch["global_orient"])

            # pred_batch[trans_key], offsets = align_smpl_to_ground_batched(pred_batch[trans_key])

            # batch["slam_pred"]["positions_xyz"], offsets = align_smpl_to_ground_batched(batch["slam_pred"]["positions_xyz"])
            # plot_traj(batch["smpl_pred"]["translation"][0])
            # plot_traj(batch["slam_pred"]["positions_xyz"][0])

            ############ UNCOMMENT FOR SCALE AND ROTATION OPTIMIZATION #####################
            # smpl_rot = pred_batch[root_key]
            slam_traj = batch["slam_pred"]["positions_xyz"]             # shape: (B, T, 3)
            slam_rot = batch["slam_pred"]["orientations_quat_wxyz"] 
            smpl_rot = pred_batch[root_key]        
            smpl_traj = pred_batch[trans_key]
            # plot_root_orient(rots[0], centers[0], smpl_rot[0],  smpl_traj[0])
            # plot_traj_2(smpl_traj[0], pelvis_t[0], "yoo")

            if not do_global:
                # scales, rotvecs, errors = optimize_transform_batched(slam_traj, smpl_traj, \
                #     smpl_rot=smpl_rot, slam_rot=slam_rot, R_offset=R_offset, t_offset=self.t_offset)
                scales, rotvecs, errors = optimize_transform_batched(slam_traj, centers, \
                    smpl_rot=rots, slam_rot=slam_rot, R_offset=R_offset, t_offset=self.t_offset)

                for scale, rotvec, error in zip(scales, rotvecs, errors):
                    # if error is not None and error < error_thresh:
                    if error is not None:
                        # print(rotvec)
                        if scale != 0.01:
                            valid_scales.append(scale)
                        valid_rotations.append(R.from_rotvec(rotvec))
                        # valid_rotations.append(R.from_rotvec([0, 0, rotvec[2]]))

                        valid_errors.append(error)

                if not valid_scales:
                    raise ValueError("No valid transformations below error threshold.")
                else:
                    print(valid_scales)
            else:
                # Append each trajectory in the batch
                for i in range(slam_traj.shape[0]):
                    slam_trajs_all.append(slam_traj[i].numpy())
                    smpl_trajs_all.append(smpl_traj[i].numpy())
                    # smpl_trajs_all.append(pelvis_t[i])
                    # smpl_trajs_all.append(centers[i])
                    slam_rots_all.append(slam_rot[i].numpy())
                    # smpl_rots_all.append(rots[i])
                    smpl_rots_all.append(smpl_rot[i].numpy())
        

        if do_global:
            global_scale, global_rot, errors = optimize_transform(slam_trajs_all, smpl_trajs_all, \
                    smpl_rot=smpl_rots_all, slam_rot=slam_rots_all, R_offset=R_offset, t_offset=self.t_offset)
            print(global_scale)
            global_rot = R.from_rotvec(global_rot)
            # global_rot = R.from_rotvec(global_rot[0])

        else:
            global_scale = np.mean(valid_scales)
            global_rot = R.concatenate(valid_rotations).mean()
        
        # import ipdb; ipdb.set_trace()
        print(global_scale)
        # plot_rotation(smpl_rot_0.numpy(), global_rot.as_rotvec(), self.optim_dataset.slam_pred["positions_xyz"], smpl_trans_0)

        # import ipdb; ipdb.set_trace()
        print(global_rot)
        # global_scale = scales
        # global_rot = markley_weighted_average(rotations, weights)
        # plot_traj(self.optim_dataset.slam_pred["positions_xyz"], "slam before rotation")
        # plot_rot(global_rot)
        # trans = np.mean(transs, axis=0)
        
        # self.logger.log({"valid_scales": valid_scales})
        # print(R.from_rotvec(global_rot).as_rotvec(degrees=True))
        # self.logger.log({"valid_scales": valid_rotations})
        # self.logger.log({"global_rot": global_rot})
        # Get angle from mean rotation (assuming it's only about Z)
        # theta = global_rot.as_rotvec()[2]  # only the Z component for 2D

        # Arrow direction
        # x = np.cos(theta)
        # y = np.sin(theta)

        # plt.figure()
        # plt.quiver(0, 0, x, y, angles='xy', scale_units='xy', scale=1, color='r')
        # plt.xlim(-1.5, 1.5)
        # plt.ylim(-1.5, 1.5)
        # plt.gca().set_aspect('equal')
        # plt.title(f"Mean Rotation: {np.degrees(theta):.2f}°")
        # plt.grid(True)
        # plt.show()
        og = self.optim_dataset.slam_pred["positions_xyz"]
        og_rot = self.optim_dataset.slam_pred["orientations_quat_wxyz"]

        # import ipdb;ipdb.set_trace()
        # global_rot = mean_2d_rotation(valid_rotations)

        # self.optim_dataset.slam_pred["positions_xyz"] = global_scale * (self.optim_dataset.slam_pred["positions_xyz"] @ global_rot.T)

        
        self.optim_dataset.slam_pred["positions_xyz"] = apply_transform(self.optim_dataset.slam_pred["positions_xyz"], global_scale, global_rot)
        # plot_traj_2(og, self.optim_dataset.slam_pred["positions_xyz"], "haha")

        # print(f"-----------{self.optim_dataset.slam_pred['orientations_quat_wxyz']}")
        if self.args.correct_rot:
            self.optim_dataset.slam_pred["orientations_quat_wxyz"] = (global_rot * R.from_rotvec(self.optim_dataset.slam_pred["orientations_quat_wxyz"])).as_rotvec()
        

        # 
        # print(f"-----------{self.optim_dataset.slam_pred['orientations_quat_wxyz']}")
        # plot_rotation(smpl_rot_0.numpy(), self.optim_dataset.slam_pred["orientations_quat_wxyz"][0], self.optim_dataset.slam_pred["positions_xyz"], smpl_trans_0)
        # plot_rotation(og_rot[0], self.optim_dataset.slam_pred["orientations_quat_wxyz"][0], self.optim_dataset.slam_pred["positions_xyz"], smpl_trans_0)



        self.optim_dataset.slam_pred["positions_xyz"], self.optim_dataset.slam_pred["orientations_quat_wxyz"] = align_smpl_to_ground(self.optim_dataset.slam_pred["positions_xyz"], self.optim_dataset.slam_pred["orientations_quat_wxyz"])
        # plot_traj_2(og, self.optim_dataset.slam_pred["positions_xyz"], "haha")
        # plot_traj(self.optim_dataset.slam_pred["positions_xyz"], "slam after scaling")



        # for index, batch in enumerate(optim_loader):
        #     pred_batch = batch["smpl_gt"] if self.smpl_gt_dir else batch["smpl_pred"]
        #     slam_xyz = batch["slam_pred"]["positions_xyz"]       # (B, T, 3)
        #     # slam_xyz, offsets = align_smpl_to_ground_batched(slam_xyz)
        #     slam_xyz = slam_xyz.numpy()
        #     slam_aa = batch["slam_pred"]["orientations_quat_wxyz"].numpy()        # (B, T, 3) - axis-angle
        #     B = len(pred_batch)
        #     for i in range(B):
        #         plot_root_orient(pred_batch[root_key][i], pred_batch[trans_key][i], slam_aa[i], slam_xyz[i])


        # if self.args.correct_rot:
        #     self.optim_dataset.slam_pred["orientations_quat_wxyz"] = apply_transform(self.optim_dataset.slam_pred["orientations_quat_wxyz"], global_scale, global_rot)


        # self.aligned_slam_pred, offsets = align_smpl_to_ground(self.aligned_slam_pred)
        # self.optim_dataset.slam_pred["positions_xyz"], offsets = align_smpl_to_ground(self.optim_dataset.slam_pred["positions_xyz"])

        # plot_traj(self.optim_dataset.slam_pred["positions_xyz"], "slam after rotation")


        for index, batch in enumerate(optim_loader):
            pred_batch = batch["smpl_gt"] if self.smpl_gt_dir else batch["smpl_pred"]
            slam_xyz = batch["slam_pred"]["positions_xyz"]       # (B, T, 3)
            print(f"Batch {index}")
            # slam_xyz, offsets = align_smpl_to_ground_batched(slam_xyz)
            slam_xyz = slam_xyz.numpy()

            slam_aa = batch["slam_pred"]["orientations_quat_wxyz"].numpy()        # (B, T, 3) - axis-angle
            closest_vertices, centers, pelvis_t, normals, rots = self.get_mesh(pred_batch[angles_key], pred_batch[trans_key], pred_batch[root_key], self.optim_dataset.smpl_pred_files[0])
            # plot_traj_2(centers[7], slam_xyz[7], "yoyo")
            # plot_root_orient(rots[7], centers[7], slam_aa[7], slam_xyz[7])
            if index == 0:
                print(slam_aa)
            B, T_ = slam_xyz.shape[:2]
            aligned_root_rot = np.zeros_like(slam_aa)
            offset = pred_batch[trans_key][:, 0] - slam_xyz[:, 0]
            
            if index == 0:
                    # self.optim_dataset.slam_pred["orientations_quat_wxyz"] = apply_transform(self.optim_dataset.slam_pred["orientations_quat_wxyz"], global_scale, global_rot)
                    R_align = self.optim_dataset.align_slam_rotations_to_smpl(pred_batch[root_key], self.optim_dataset.slam_pred["orientations_quat_wxyz"])
                    print(R_align.as_rotvec(degrees=True))
                    R_align = R.from_rotvec(R_align.as_rotvec()[[0, 2, 1]])

                    # plot_rot(R_align)

            if index == 0:
                self.R_smpl_t0 = smpl_global_orient(pred_batch[root_key][0])
                # print(self.R_smpl_t0)

            for i in range(B):
                # plot_traj(trans_check, "adding raw t_offset")
                # plot_traj(trans_transformed, "adding T @ t_offset")
                # plot_traj(pred_batch[trans_key][i], "trajectory")

                if self.args.correct_rot:
                    # R_align = R.from_rotvec(pred_batch[root_key][i][0]).as_matrix() @ R.from_rotvec(slam_aa[i][0]).as_matrix().T
                    # R_align = R.from_matrix(R_align)
                    cam_pos = slam_xyz[i]                         # (T, 3)
                    cam_rot = R.from_rotvec(slam_aa[i])           # list of Rotation objects

                    # Compute root position = camera position - rotated offset
                    root_pos = cam_pos - cam_rot.apply(self.t_offset)  # (T, 3)

                    # Initialize first root rotation
                    root_R = R_align * cam_rot[0]  # same as R_smpl0
                    # root_R = R.from_rotvec(batch["smpl_pred"]["root_ori_aa"][i][0]) * cam_rot[0]
                    # root_R = R.from_rotvec(batch["smpl_pred"]["root_ori_aa"][i][0])
                    root_rot = [root_R]

                    
                    # for t in range(1, T_):
                        # import ipdb; ipdb.set_trace()
                        # delta_R_cam = cam_rot[t-1].inv() * cam_rot[t]
                        # root_R = root_rot[-1] * delta_R_cam       # Accumulate delta at root level
                        # root_rot.append(root_R)

                    for t in range(1, T_):
                        root_R = R_align * cam_rot[i]       # Accumulate delta at root level
                        root_rot.append(root_R)

                    # import ipdb; ipdb.set_trace()
                    # Convert root_rot to axis-angle
                    # aligned_root_rot[i] = R.from_quat([r.as_quat() for r in root_rot]).as_rotvec()
                    # aligned_root_rot[i] = np.stack([r.as_rotvec() for r in root_rot])
                    # aligned_root_rot[i] = slam_aa[i]

                # import matplotlib.pyplot as plt
                # # print("inside batch")
                T = torch.Tensor([
                        [1,  0,  0],   # x becomes -x
                        [0,  0, 1],   # z becomes -y
                        [0,  -1,  0]    # y becomes z
                    ])
                
                # print(self.t_offset)
                # fig = plt.figure()
                # ax = fig.add_subplot(111, projection='3d')

                # # Plot original
                t_offset_transformed = torch.matmul(T, torch.Tensor(self.t_offset)) # result: (3,)
                trans_transformed = pred_batch[trans_key][i] + t_offset_transformed
                trans_transformed = trans_transformed

                og_slam_xyz = slam_xyz[i]

                # vv = slam_xyz[i] - R.from_rotvec(slam_aa[i]).apply(self.t_offset)
                vv = slam_xyz[i] - R.from_rotvec(pred_batch[root_key][i]).apply(self.t_offset)
                # plot_root_orient(slam_aa[i], og_slam_xyz, slam_aa[i], vv)

                offset = pred_batch[trans_key][i][0] - vv[0]
                vv_ = vv + offset.unsqueeze(0).numpy()

                num = str(index) + str(i)
                # import ipdb; ipdb.set_trace()
                rotations, translations = slam_to_smpl(slam_xyz[i], slam_aa[i], pred_batch[trans_key][i].numpy(), pred_batch[root_key][i].numpy(), R_offset, self.t_offset, num)
                # rotations, translations = slam_to_smpl(slam_xyz[i], slam_aa[i], pelvis_t[i], pred_batch[root_key][i].numpy(), R_offset, self.t_offset, num)
                # rotations, translations = slam_to_smpl(slam_xyz[i], slam_aa[i], centers, rots, R_offset, self.t_offset, num)
                aligned_root_rot[i] = rotations
                vv_ = translations

                # Call this after your transformation:
                # plot_rotvecs(rotations, title="Aligned SLAM Rotations in SMPL Frame")
                # if i == 7:
                #     rotations, translations = slam_to_smpl(slam_xyz[i], slam_aa[i], pred_batch[trans_key][i].numpy(), pred_batch[root_key][i].numpy(), self.t_offset, num)
                #     plot_root_orient(rotations, translations, slam_aa[i],  slam_xyz[i])

                # slam_xyz[i] = offset[i].unsqueeze(0) + slam_xyz[i]
                # new_offset = slam - trans_smpl
                # slam_xyz[i] = trans_transformed + new_offset
                # slam_xyz[i] = offset[i].unsqueeze(0) + slam_xyz[i] + t_offset_transformed
                # plot_root_orient(pred_batch[root_key][i], og_slam_xyz, slam_aa[i], vv_)
                

                # plot_root_orient(pred_batch[root_key][i], pred_batch[trans_key][i], aligned_root_rot[i], vv_)
                # trans_check = pred_batch[trans_key][i] + self.t_offset
                # ax.plot(pred_batch[trans_key][i][:, 0], pred_batch[trans_key][i][:, 1], pred_batch[trans_key][i][:, 2], label='Original', color='blue')

                # ax.plot(slam_xyz[i][:, 0], slam_xyz[i][:, 1], slam_xyz[i][:, 2], label='slam', color='green')

                # # Plot raw offset version
                # # ax.plot(trans_check[:, 0], trans_check[:, 1], trans_check[:, 2], label='Raw Offset', color='green')

                # # Plot transformed offset
                # ax.plot(trans_transformed[:, 0], trans_transformed[:, 1], trans_transformed[:, 2], label='Transformed Offset', color='red')

                # # Final plot settings
                # ax.set_title("Trajectory Comparison")
                # ax.set_xlabel("X")
                # ax.set_ylabel("Y")
                # ax.set_zlabel("Z")
                # ax.legend()
                # plt.show()


                # Optionally update position as well to reflect root joint position
                # slam_xyz[i] = root_pos
                # import ipdb; ipdb.set_trace()
                    
                # slam_xyz[i] = slam_xyz[i].numpy()
                
                # slam_rot = batch["slam_pred"]["orientations_quat_wxyz"].numpy()
                # B = slam_xyz.shape[0]
                # for i in range(B):
                #     slam_rot[i] = R.as_rotvec(R_align * R.from_rotvec(slam_rot[i]))
            
            
            # Align
            # aligned_xyz = apply_transform(slam_xyz, global_scale, global_rot)

            # Align orientations
            # slam_rot = dataset.align_coordinates(slam_rot)  # returns Rotation obj
            # slam_rot = global_rot * slam_rot
            # slam_rot = slam_rot.as_rotvec()

                # Save
                # self.optim_dataset.save_aligned_results(batch["path"][i], vv_, aligned_root_rot[i], self.args.correct_rot, Path(self.args.save_path_prefix))
                self.optim_dataset.save_aligned_results(batch["path"][i], vv_, aligned_root_rot[i], self.args.correct_rot, Path(self.args.save_path_prefix))


    
    def test_dataloader(self, path=None):
        tyro.extras.set_accent_color("blue")
        if stage == "test" and self.config.test_data:
            with open(self.config.test_data, 'rb') as f:
                test_split = pickle.load(f)
        
        self.config.list_of_views = ["socket1", "socket2", "socket3", "socket4", "socket5", "socket6"]

        if path is not None:
            self.config.smpl_root = path

        # print(test_split)

        self.test_set = BabelDataset(test_split, 60,
                            dataset_roots=self.config.video_path,
                            airsim_rec_roots=self.config.airsim_rec_path,
                            smpl_roots=self.config.smpl_root,
                            list_of_views=self.config.list_of_views,
                            transform=None,
                            subsample=3,
                            image_size=(224, 224),
                            hdf5=False,
                            load_airsim_rec=False)
        if self.test_set is None:
            return None
        return DataLoader(
            self.test_set,
            batch_size=self.batch_size,
            num_workers=1,
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=1,
        )
    
    def get_global_joint_positions(self, smplx_angles_aa: torch.Tensor, betas: torch.Tensor, gender: torch.Tensor,
                                   trans: Optional[torch.Tensor], root_orient: Optional[torch.Tensor]):
        bs = smplx_angles_aa.shape[0]
        joint_positions_global = torch.zeros(bs, self.video_shape,
                                             self.num_predict_joint_angles + 1, 3,
                                             device=self.device)
        
        # print(gender.shape)

        for i in range(bs):
            kwargs = {}
            if trans is not None:
                kwargs["translation"] = trans[i]

            if root_orient is not None:
                kwargs["orientation"] = root_orient[i]

            joint_positions_global[i] = self.smpl_to_joint_pos(
                smplx_angles=smplx_angles_aa[i],
                gender=gender[i],
                betas=betas[i],
                **kwargs
            )

        # joint_positions_global = self.smpl_to_joint_pos(
        #     smplx_angles=smplx_angles_aa,
        #     gender=gender,
        #     betas=betas        )

        return joint_positions_global
    
    def test_step(self):
        batch_size, C, T, H, W = next(iter(batch["images"].values())).shape

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        (y_hat, pose_tokens,
         joint_positions_hat, smplx_angles_6d_hat, smplx_angles_aa_hat,
         relative_translation_hat, relative_orientation_6d_hat) = self(**batch)

        end.record()

        torch.cuda.synchronize()
        print(f"Inference time: {start.elapsed_time(end)} seconds, {joint_positions_hat.shape}")

        joint_positions = batch["joint_positions"][:, :, :(self.config.num_predict_joint_angles + 1)]
        poses_6d = batch["poses_6d"][..., 6:(self.config.num_predict_joint_angles + 1) * 6]

        rot_mats = aa2matrot(batch["root_orient"].view(-1, 3)).view(batch_size, -1, 3, 3)
        relative_translation, relative_orientation_rot_mat = calculate_relative_poses_and_orientations(rot_mats,
                                                                                                       batch["trans"])
        relative_orientation_6d = matrot2sixd(relative_orientation_rot_mat.view(-1, 3, 3)).view(batch_size, -1, 6)
        relative_translation_hat[:, 0] = relative_translation[:, 0]
        relative_orientation_6d_hat[:, 0] = relative_orientation_6d[:, 0]

        relative_orientation_rot_mat_hat = sixd2matrot(relative_orientation_6d_hat.view(-1, 6)).reshape(batch_size, -1, 3, 3)
        trans_global_hat, orient_global_matrot_hat = batch_rigid_transform_rel(relative_orientation_rot_mat_hat, relative_translation_hat,
                                                                               parents=torch.arange(-1,
                                                                                                    relative_orientation_rot_mat_hat.shape[
                                                                                                        1] - 1)
                                                                               )
        orient_global_matrot_hat = orient_global_matrot_hat[..., :3, :3]

        y_pred = torch.softmax(y_hat, dim=-1)
        fake_y = torch.zeros_like(y_pred, device=self.device)
        conf_mat_test = self.conf_mat_test(y_pred, fake_y)


        orient_global_aa_hat = matrot2aa(orient_global_matrot_hat.view(-1, 3, 3)).view(batch_size, -1, 3)

        joint_positions_global_hat = self.get_global_joint_positions(smplx_angles_aa=smplx_angles_aa_hat,
                                                                     betas=batch["betas"],
                                                                     gender=batch["gender"],
                                                                     trans=trans_global_hat,
                                                                     root_orient=orient_global_aa_hat
                                                                     )
        joint_positions_global = self.get_global_joint_positions(smplx_angles_aa=batch["poses"],
                                                                 betas=batch["betas"],
                                                                 gender=batch["gender"],
                                                                 trans=batch["trans"],
                                                                 root_orient=batch["root_orient"]
                                                                 )

        orient_global_matrot = aa2matrot(batch["root_orient"].view(-1, 3)).view(batch_size, -1, 3, 3)
        joint_angles_rotmat_hat = aa2matrot(smplx_angles_aa_hat.view(-1, 3)).view(batch_size, T, -1, 3, 3)
        joint_angles_rotmat = aa2matrot(batch["poses"][..., 3:(self.config.num_predict_joint_angles + 1) * 3].reshape(-1, 3)).reshape(batch_size, T,  self.config.num_predict_joint_angles, 3, 3)
        metrics, extra_metrics = self.get_metrics(y_pred, None, None,
                                                  joint_positions_hat, joint_positions,
                                                  joint_positions_global_hat, joint_positions_global,
                                                  joint_angles_rotmat_hat, joint_angles_rotmat,
                                                  trans_global_hat, batch["trans"],
                                                  orient_global_matrot_hat, orient_global_matrot,
                                                  batch["video_length"])

        for k, v in metrics.items():
            self.test_metrics_acc[k].append(v)

        for k, v in extra_metrics.items():
            self.test_metrics_acc[k].append(v)

    def on_test_epoch_end(self):
        # LENGTH ADJUSTED METRICS

        valids = torch.tensor(self.test_metrics_acc["num_poses"])
        valids_sum = valids.sum()
        normalized_metrics = {}
        for k, v in self.test_metrics_acc.items():
            if k == "num_poses":
                print('This is the number of poses', self.test_metrics_acc[k])
                continue
            v = torch.tensor(v)

            if len(v) == len(valids):
                # Use valids to weight this metric (per-frame)
                normalized_metrics[k] = (v * valids).sum() / valids_sum

            elif k.endswith("_ate") or k.endswith("_mre"):
                # Per-sequence list — normalize by number of entries
                normalized_metrics[k] = v.mean()

        self.log_metrics(normalized_metrics, prefix="test_epoch", batch_size=1)

    
    def log_metrics(self, metrics: Dict[str, torch.tensor],
                    prefix: Literal["train", "train_epoch", "val", "val_epoch", "test", "test_epoch"], batch_size: int):
        for k, v in metrics.items():
            # self.logger.experiment.log(f"{prefix}/metrics/{k}", v, batch_size=batch_size, sync_dist=True)
            self.logger.log({f"{prefix}/metrics/{k}": v})
            self.logger.log({f"nan count": self.nan_counter})
            # self.logger.experiment.log({"test/metrics": metrics})
        
        self.logger.log({"test/metrics_table": wandb.Table(columns=["Metric", "Value"], data=[[k, v] for k, v in metrics.items()])}),



    def smpl_to_joint_pos(self, smplx_angles: Tensor, betas, gender,
                          translation: Optional[Tensor] = None, orientation: Optional[Tensor] = None,
                          return_verts=False):
        """
        Using a smpl body model it obtains the pose of the person.

        smpl_poses: T x (J*3) or T x 165 , where 165 is all smplx poses and is cut to just 63

        return
        doesnt return the root joint
        joint_positions: T x J x 3
        """
        if smplx_angles.shape[-1] == 165:
            smplx_angles = smplx_angles[:, 3:3 + self.num_predict_joint_angles * 3]
        
        # print('smplx shape', smplx_angles.shape)

        # smplx_angles = smplx_angles.view(self.video_shape, self.num_predict_joint_angles * 3)  # T x (J*3)

        # pad to be T x (BODY_JOINT_ANGLES_SMPLX * 3)
        pad_right = (BODY_JOINT_ANGLES_SMPLX - self.num_predict_joint_angles) * 3
        padded_smplx_angles = F.pad(smplx_angles, (0, pad_right))

        body_params = {
            'body_pose': padded_smplx_angles,  # controls the body
            'betas': betas.repeat(self.video_shape, 1),  # controls the body shape. Body shape is static
        }
        if translation is not None:
            body_params["transl"] = translation

        if orientation is not None:
            body_params["global_orient"] = orientation

        if gender == 0:
            pose = self.body_model_male(return_verts=return_verts, return_shaped=False,
                                        use_only_num_joints=self.num_predict_joint_angles + 1, **body_params)
        else:
            pose = self.body_model_female(return_verts=return_verts, return_shaped=False,
                                          use_only_num_joints=self.num_predict_joint_angles + 1, **body_params)

        # import ipdb; ipdb.set_trace()

        if return_verts:
            return pose.joints[:, :self.num_predict_joint_angles + 1], pose.vertices
        else:
            return pose.joints[:, :self.num_predict_joint_angles + 1]

    def metrics_setup(self):
        gt_batches = self.test_dataloader()
        num_batches = len(gt_batches)
        
        print(f'Number of batches: {num_batches}')

        pred_path = Path("reconstructions/align_to_smpl_batch_800_overlap_max_age_25_yaw_exp/")
        # pred_path = Path("reconstructions/align_to_smpl_batch_1200_max_age_25_yaw_exp/")
        # pred_path = Path("data_dir/test_labeled_data_person_0.8")
        # pred_path = Path("data_dir/test_labeled_data_person_0.2")

        with torch.no_grad():
            for i, batch in enumerate(tqdm(gt_batches, desc="Evaluating", total=len(gt_batches))):
                # if i == 239:
                #     continue
                batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

                # self.batch_size = 4
                # batch = batch.to(self.device)
                skip_batch = False
                # if i >= 55:
                # #     self.on_test_epoch_end()
                #     break
                images_dict = batch["images"]
                # Use first camera view (assuming multiple views)
                image_tensor = list(images_dict.values())[0]
                batch_size, C, T, H, W = image_tensor.shape
                # batch_size, C, T, H, W = 4, 3, 50, 224, 224
                # batch_size = self.batch_size
                # print(batch_size, C, T, H, W)

                # print(f"Batch {i}:")
                # print(batch.keys())
                joint_positions_hat = torch.zeros(batch_size, self.video_shape,
                                            self.num_predict_joint_angles + 1, 3,
                                            device=self.device)
                orient_global_matrot_hat_list = []
                smplx_angles_aa_hat_list = []
                trans_global_hat_list = []
                # print(batch["metadata"])
                for j, (path, segment) in enumerate(zip(batch["metadata"]['amass_path'], batch["metadata"]["seg_id"])):

                    pred_batch = pred_path / path / segment / "prediction.npz"
                    try:
                        pred = np.load(pred_batch, allow_pickle=True)
                    except FileNotFoundError as ex:
                        skip_batch = True


                    if torch.isnan(torch.tensor(pred["joint_angles_aa"])).any():
                        print(torch.isnan(torch.tensor(pred["joint_angles_aa"])).sum())
                        print("NaN in joint angles")
                        self.nan_counter += 1
                        skip_batch = True
                        break

                    orient_global_matrot_hat_list.append(torch.tensor(pred["root_ori_aa"]))   # (1, 3) or (3,)
                    smplx_angles_aa_hat_list.append(torch.tensor(pred["joint_angles_aa"]))    # (T, J, 3)
                    trans_global_hat_list.append(torch.tensor(pred["translation"]))  

                    smplx_angles_aa_ = torch.Tensor(pred["joint_angles_aa"]).view(self.video_shape,
                                                    self.num_predict_joint_angles * 3).to(self.device)  # T x (J*3)
                    
                    # pad to be T x (BODY_JOINTS_SMPLX * 3)
                    pad_right = (BODY_JOINT_ANGLES_SMPLX - self.num_predict_joint_angles) * 3
                    padded_smplx_angles = F.pad(smplx_angles_aa_, (0, pad_right))

                    joint_position_hat = self.smpl_to_joint_pos(padded_smplx_angles, batch["betas"][j], batch["gender"][j].item())
                    # joint_position_hat = self.smpl_to_joint_pos(padded_smplx_angles, batch["betas"][j], batch["gender"][j].item(), orientation=torch.tensor(pred["root_ori_aa"]))


                    # joint_position_hat[j, :3] = joint_position_hat.view(torch.Tensor(pred["root_ori_aa"])
                    joint_positions_hat[j] = joint_position_hat.view(self.video_shape, self.num_predict_joint_angles + 1, 3)

                    # print(joint_positions_hat.shape, joint_positions.shape)
                if skip_batch:
                    continue
                
                orient_global_aa_hat = torch.stack(orient_global_matrot_hat_list, dim=0).to(self.device)   # (B, 3)
                smplx_angles_aa_hat = torch.stack(smplx_angles_aa_hat_list, dim=0).to(self.device)            # (B, T, J, 3)
                trans_global_hat = torch.stack(trans_global_hat_list, dim=0).to(self.device)                  # (B, T, 3) or (B, 3)         # (T, 3) or (1, 3)
                                

                # print(f"Inference time: {start.elapsed_time(end)} seconds, {joint_positions_hat.shape}")

                joint_positions = batch["joint_positions"][:, :, :(self.num_predict_joint_angles + 1)]

                assert joint_positions_hat.shape == joint_positions.shape
                poses_6d = batch["poses_6d"][..., 6:(self.num_predict_joint_angles + 1) * 6]

                rot_mats = aa2matrot(batch["root_orient"].view(-1, 3)).view(self.batch_size, -1, 3, 3)
                relative_translation, relative_orientation_rot_mat = calculate_relative_poses_and_orientations(rot_mats,
                                                                                                            batch["trans"])                                        
                relative_orientation_6d = matrot2sixd(relative_orientation_rot_mat.view(-1, 3, 3)).view(self.batch_size, -1, 6)


                rot_mats_hat = aa2matrot(orient_global_aa_hat.view(-1, 3)).view(self.batch_size, -1, 3, 3)
                relative_translation_hat, relative_orientation_rot_mat_hat = calculate_relative_poses_and_orientations(rot_mats_hat,
                                                                                                            trans_global_hat)
                                                                                            
                    # relative_translation_hat[:, 0] = relative_translation[:, 0]
                    # relative_orientation_6d_hat[:, 0] = relative_orientation_6d[:, 0]

                    # relative_orientation_rot_mat_hat = sixd2matrot(relative_orientation_6d_hat.view(-1, 6)).reshape(self.batch_size, -1, 3, 3)
                    # trans_global_hat, orient_global_matrot_hat = batch_rigid_transform_rel(relative_orientation_rot_mat_hat, relative_translation_hat,
                    #                                                                     parents=torch.arange(-1,
                    #                                                                                             relative_orientation_rot_mat_hat.shape[
                    #                                                                                                 1] - 1)
                    #                                                                     )
                    
                    # orient_global_matrot_hat = orient_global_matrot_hat[..., :3, :3]

                    # y_pred = torch.softmax(y_hat, dim=-1)
                    # fake_y = torch.zeros_like(y_pred, device=self.device)
                    # conf_mat_test = self.conf_mat_test(y_pred, fake_y)


                    # orient_global_aa_hat = matrot2aa(orient_global_matrot_hat.view(-1, 3, 3)).view(self.batch_size, -1, 3)
                # orient_global_aa_hat = torch.Tensor(pred["root_ori_aa"])
                # import ipdb; ipdb.set_trace()

                joint_positions_global_hat = self.get_global_joint_positions(smplx_angles_aa=smplx_angles_aa_hat,
                                                                            betas=batch["betas"],
                                                                            gender=batch["gender"],
                                                                            trans=trans_global_hat,
                                                                            root_orient=orient_global_aa_hat
                                                                            )
                joint_positions_global = self.get_global_joint_positions(smplx_angles_aa=batch["poses"],
                                                                        betas=batch["betas"],
                                                                        gender=batch["gender"],
                                                                        trans=batch["trans"],
                                                                        root_orient=batch["root_orient"]
                                                                        )
                orient_global_matrot = aa2matrot(batch["root_orient"].view(-1, 3)).view(self.batch_size, -1, 3, 3)
                orient_global_matrot_hat = aa2matrot(orient_global_aa_hat.view(-1, 3)).view(self.batch_size, -1, 3, 3)
                joint_angles_rotmat_hat = aa2matrot(smplx_angles_aa_hat.view(-1, 3)).view(self.batch_size, T, -1, 3, 3)
                joint_angles_rotmat = aa2matrot(batch["poses"][..., 3:(self.num_predict_joint_angles + 1) * 3].reshape(-1, 3)).reshape(self.batch_size, T,  self.num_predict_joint_angles, 3, 3)
                # import ipdb; ipdb.set_trace()
                # self.batch_size  = 4

                metrics, extra_metrics = self.get_metrics(None, None, None, smplx_angles_aa_hat,
                                            joint_positions_hat, joint_positions,
                                            joint_positions_global_hat, joint_positions_global,
                                            joint_angles_rotmat_hat, joint_angles_rotmat,
                                            trans_global_hat, batch["trans"],
                                            orient_global_matrot_hat, orient_global_matrot,
                                            relative_translation_hat, relative_translation,
                                            batch["video_length"])

                for k, v in metrics.items():
                    self.test_metrics_acc[k].append(v)
                    if k == "mean_translation_error":
                        seq_mte = f"{str(batch['metadata']['amass_path'][0])}_ate"
                        self.test_metrics_acc[seq_mte].append(metrics["mean_translation_error"])
                    elif k == "mean_rot_error":
                        seq_mte = f"{str(batch['metadata']['amass_path'][0])}_mre"
                        self.test_metrics_acc[seq_mte].append(metrics["mean_rot_error_deg"])

                
                # import ipdb; ipdb.set_trace()

                for k, v in extra_metrics.items():
                    self.test_metrics_acc[k].append(v)


        self.on_test_epoch_end()



    
    def get_metrics(self, y_pred, y, conf_mat, smplx_angles_aa_hat,
                    joint_positions_hat, joint_positions,
                    joint_positions_global_hat, joint_positions_global,
                    joint_angles_rotmat_hat, joint_angles_rotmat,
                    translation_hat, translation,
                    orientation_rot_mat_hat, orientation_rot_mat,
                    relative_translation_hat, relative_translation,
                    video_lengths) -> Tuple[
        Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B, T, J, _ = joint_positions_hat.shape

        valid_mask = (torch.arange(T).view(1, T, 1, 1).expand(B, T, J, -1).to(self.device) <
                      video_lengths.view(B, 1, 1, 1))
        valid_mask_batch = (torch.arange(T).view(1, T).expand(B, T).to(self.device) <
                      video_lengths.view(B, 1))

        # compute translation error
        translation_error = torch.norm(translation_hat - translation, dim=-1)
        translation_error[:, 0] = 0  # root joint
        translation_error = translation_error * valid_mask_batch
        mean_translation_error = translation_error.sum() / valid_mask_batch.sum().clamp(min=1).squeeze()

        # compute individual axes
        diff = translation_hat[..., :2] - translation[..., :2]

        xy_translation_error = torch.norm(diff, dim=-1)
        # xy_translation_error = torch.norm(translation_hat[:2] - translation[:2], dim=-1)
        xy_translation_error[:, 0] = 0  # root joint
        xy_translation_error = xy_translation_error * valid_mask_batch
        xy_mean_translation_error = xy_translation_error.sum() / valid_mask_batch.sum().clamp(min=1).squeeze()


        # compute individual axes
        # Extract Z coordinate (shape → (1, 50))
        z_hat = translation_hat[..., 2]
        z_gt  = translation[..., 2]
        # Absolute error per frame
        z_translation_error = torch.abs(z_hat - z_gt)         # shape (1, 50)
        z_translation_error[:, 0] = 0  # root joint
        z_translation_error = z_translation_error * valid_mask_batch
        z_mean_translation_error = z_translation_error.sum() / valid_mask_batch.sum().clamp(min=1).squeeze()


        # compute relativec translation error
        rel_translation_error = torch.norm(relative_translation_hat - relative_translation, dim=-1)
        rel_translation_error[:, 0] = 0  # root joint
        rel_translation_error = rel_translation_error * valid_mask_batch
        mean_rel_translation_error = rel_translation_error.sum() / valid_mask_batch.sum().clamp(min=1).squeeze()


        # compute |RTR - I| error
        rot_error = torch.norm(torch.matmul(orientation_rot_mat_hat, orientation_rot_mat.transpose(2, 3)) - torch.eye(3).to(self.device), dim=[-2, -1])
        rot_error = rot_error * valid_mask_batch
        mean_rot_error = rot_error.sum(dim=[0, 1]) / valid_mask_batch.sum(dim=[0, 1]).clamp(min=1).squeeze()

        # compute orientation error in degrees
        valid_rotmat_hat = orientation_rot_mat_hat[valid_mask_batch]
        valid_rotmat = orientation_rot_mat[valid_mask_batch]
        rot_error = angle_between(valid_rotmat_hat, valid_rotmat)
        rot_error_deg = radian_to_degree(rot_error).mean()


        # compute joint angle error
        valid_rotmat_hat = joint_angles_rotmat_hat[valid_mask_batch].reshape(-1, 3, 3)
        valid_rotmat = joint_angles_rotmat[valid_mask_batch].reshape(-1, 3, 3)
        joint_angle_error = angle_between(valid_rotmat_hat, valid_rotmat)
        joint_angle_error_deg = radian_to_degree(joint_angle_error).mean()

        # motion jerk
        # import ipdb; ipdb.set_trace()
        joint_positions_global_hat_m = joint_positions_global_hat
        jerk_hat = ((joint_positions_global_hat_m[:, 3:] - 3 * joint_positions_global_hat_m[:, 2:-1] + 3 * joint_positions_global_hat_m[:, 1:-2] - joint_positions_global_hat_m[:, :-3]) * (self.FPS ** 3)).norm(dim=-1)
        mean_jerk_hat = jerk_hat[valid_mask[:, 3:].squeeze(-1)].mean()
        if torch.isnan(mean_jerk_hat):
            mean_jerk_hat = torch.tensor(0.0)

        joint_positions_global_cm = joint_positions_global
        jerk = ((joint_positions_global_cm[:, 3:] - 3 * joint_positions_global_cm[:, 2:-1] + 3 * joint_positions_global_cm[:, 1:-2] - joint_positions_global_cm[:, :-3]) * (self.FPS ** 3)).norm(dim=-1)
        mean_jerk = jerk[valid_mask[:, 3:].squeeze(-1)].mean()
        if torch.isnan(mean_jerk):
            mean_jerk = torch.tensor(0.0)
        
        # import ipdb; ipdb.set_trace()
        # print(joint_positions_global_hat)
        # print(joint_positions_global)
        pa_mpjpe = []
        for i in range(B):
            joint_positions_global_hat_valid = joint_positions_global_hat[i][valid_mask_batch[i].squeeze(-1)]
            # print(joint_positions_global_hat_valid.shape)
            joint_positions_global_valid = joint_positions_global[i][valid_mask_batch[i].squeeze(-1)]
            # print(joint_positions_global_valid.shape)
            # import ipdb; ipdb.set_trace()

            pa_mpjpe.append(compute_pa_mpjpe(joint_positions_global_hat_valid, joint_positions_global_valid))
            # except RuntimeError as e:
            #     self.nan_counter += 1
            #     # import ipdb; ipdb.set_trace()
            #     if torch.isnan(joint_positions_global_hat).any() or torch.isinf(joint_positions_global_hat).any():
            #         print("NaNs or Infs in predicted joints")
            #     if torch.isnan(joint_positions_global).any() or torch.isinf(joint_positions_global).any():
            #         print("NaNs or Infs in GT joints")
            #     print(e)
        # print(pa_mpjpe)
        mpa_mpjpe = torch.stack(pa_mpjpe).mean(0)
        # print(mpa_mpjpe)


        joint_positions_hat = joint_positions_hat * valid_mask
        joint_positions = joint_positions * valid_mask
        global_positions_hat = joint_positions_global_hat * valid_mask
        global_positions = joint_positions_global * valid_mask

        pje = torch.norm(joint_positions_hat - joint_positions, dim=-1)
        global_pje = torch.norm(global_positions_hat - global_positions, dim=-1)
        # check that global_pje is not nan
        if torch.isnan(global_pje).any() or torch.isinf(global_pje).any():
            print("Global PJE is nan or inf")
            print(global_positions_hat, global_positions)

        if torch.isnan(pje).any() or torch.isinf(pje).any():
            print("PJE is nan or inf")
            print(joint_positions_hat, joint_positions)

        if torch.isnan(mpa_mpjpe).any() or torch.isinf(mpa_mpjpe).any():
            print("PA MPJPE is nan or inf")
            print(joint_positions_hat, joint_positions)

        mpjpe = torch.mean(pje, dim=-1).sum() / valid_mask_batch.sum().clamp(min=1)
        global_mpjpe = torch.mean(global_pje, dim=-1).sum() / valid_mask_batch.sum().clamp(min=1)

        spje = pje.sum(dim=[0, 1])
        global_spje = global_pje.sum(dim=[0, 1])

        pjmpe = spje / valid_mask_batch.sum().clamp(min=1)
        global_pjmpe = global_spje / valid_mask_batch.sum().clamp(min=1)

        pjpe = {}
        for i, joint_name in enumerate(SMPLX_JOINT_NAMES[:BODY_JOINTS_SMPLX]):
            pjpe[f"mpjpe_{joint_name}"] = pjmpe[i]
            pjpe[f"global_mpjpe_{joint_name}"] = global_pjmpe[i]

        # Adjusted MPJAPE computation
        mpjape = torch.sum(torch.abs(joint_positions_hat - joint_positions), dim=-1)
        global_mpjape = torch.sum(torch.abs(global_positions_hat - global_positions), dim=-1)
        mpjape = mpjape.sum() / valid_mask.sum()  # Again, ensure not to divide by zero
        global_mpjape = global_mpjape.sum() / valid_mask.sum()  # Again, ensure not to divide by zero

        # top 1 norm score (macro accuracy)
        if conf_mat is not None:
            diag_non_nan = (conf_mat.diag() / conf_mat.sum(1))
            diag_non_nan = diag_non_nan[~torch.isnan(diag_non_nan)]
            top1_norm = torch.mean(diag_non_nan)
        else:
            top1_norm = torch.tensor(0.0)

        if y is not None:
            top_k_accuracy_metrics = {}
            for k in [3, 5]:  # Example: logging top-1 and top-5 accuracy
                top_k_acc: Tensor = top_k_accuracy(y_pred, y, top_k=k)
                top_k_accuracy_metrics[f"train_top_{k}_acc"] = top_k_acc

            acc =  accuracy(y_pred, y, task="multiclass", num_classes=self.num_classes)
            f1 = f1_score(y_pred, y, task="multiclass", num_classes=self.num_classes)
        else:
            acc = torch.nan
            f1 = torch.nan
            top_k_accuracy_metrics = {}

        metrics = {
            "accuracy": acc,
            "f1": f1,
            "total_mpjpe": mpjpe,
            # uses joint_positions_global_hat
            "total_pa_mpjpe": mpa_mpjpe,
            "total_mpjape": mpjape,
            # uses joint_positions_global_hat
            "global_mpjpe": global_mpjpe,
            # uses joint_positions_global_hat
            "global_mpjape": global_mpjape,
            "top1_norm": top1_norm,
            "mean_translation_error": mean_translation_error,
            "xy_translation_error": xy_mean_translation_error,
            "z_translation_error": z_mean_translation_error,
            "mean_relative_translation_error": mean_rel_translation_error,
            "mean_rot_error": mean_rot_error,
            "mean_rot_error_deg": rot_error_deg,
            # uses joint_positions_global_hat
            "mean_jerk_hat": mean_jerk_hat,
            "mean_jerk": mean_jerk,
            "mean_joint_angle_error_deg": joint_angle_error_deg,
            **top_k_accuracy_metrics,
            **pjpe,
        }

        extra_metrics = {
            "num_poses": valid_mask_batch.sum().item()
        }
        return metrics, extra_metrics
    
    def get_predictions():
        pass
            


if __name__ == "__main__":
    eval_config = tyro.cli(EvalConfig)
    if eval_config.load_eval_config:
        print(eval_config.load_eval_config)
        print(f"Loading pre-set config from: {eval_config.load_eval_config}")
        eval_config: EvalConfig = yaml.load(eval_config.load_eval_config.read_text(), Loader=yaml.Loader)

    stage = "test"
    slam_ego_action = SlamEgoAction(stage, eval_config)
    logger = wandb.init(project="slam_ego_action", name="align_to_smpl_batch_800_overlap_max_age_25_yaw_exp", entity="tanshiv2")
    # logger = wandb.init(project="slam_ego_action", name="align_to_smpl_og", entity="tanshiv2")
    slam_ego_action.logger = logger
    slam_ego_action.metrics_setup()
