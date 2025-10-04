import torch
import torch.nn.functional as F
from typing import Tuple, Dict

# Metrics from torchmetrics or similar
from droid_slam.utils.metrics.rotations import angle_between, radian_to_degree
from droid_slam.utils.metrics.metrics import compute_pa_mpjpe, top_k_accuracy
from smplx.joint_names import JOINT_NAMES as SMPLX_JOINT_NAMES
from torch import Tensor
from torch.nn import functional as F
from torchmetrics.functional import accuracy, f1_score
BODY_JOINT_ANGLES_SMPLX = 21
BODY_JOINTS_SMPLX = BODY_JOINT_ANGLES_SMPLX + 1


def get_metrics(self, y_pred, y, conf_mat,
                    joint_positions_hat, joint_positions,
                    joint_positions_global_hat, joint_positions_global,
                    joint_angles_rotmat_hat, joint_angles_rotmat,
                    translation_hat, translation,
                    orientation_rot_mat_hat, orientation_rot_mat,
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

        pa_mpjpe = []
        for i in range(B):
            joint_positions_global_hat_valid = joint_positions_global_hat[i][valid_mask_batch[i].squeeze(-1)]
            joint_positions_global_valid = joint_positions_global[i][valid_mask_batch[i].squeeze(-1)]
            pa_mpjpe.append(compute_pa_mpjpe(joint_positions_global_hat_valid, joint_positions_global_valid))
        mpa_mpjpe = torch.stack(pa_mpjpe).mean(0)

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
            "total_pa_mpjpe": mpa_mpjpe,
            "total_mpjape": mpjape,
            "global_mpjpe": global_mpjpe,
            "global_mpjape": global_mpjape,
            "top1_norm": top1_norm,
            "mean_translation_error": mean_translation_error,
            "mean_rot_error": mean_rot_error,
            "mean_rot_error_deg": rot_error_deg,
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



