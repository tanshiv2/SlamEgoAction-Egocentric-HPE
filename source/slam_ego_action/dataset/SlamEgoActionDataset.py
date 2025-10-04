from torch.utils.data import Dataset
import numpy as np
import re
from pathlib import Path
from torch.utils.data import DataLoader
import os
from scipy.spatial.transform import Rotation as R
import sys
import torch

class SlamEgoActionDataset(Dataset):
    def __init__(self, slam_pred_dir, smpl_pred_dir, smpl_gt_dir=None, segment_len=50, transform=None):
        self.segment_len = segment_len
        self.transform = transform
        self.smpl_pred_dir = smpl_pred_dir
        self.slam_pred_dir = slam_pred_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.smpl_gt_files = False
        self.use_smpl_gt = True
        self.use_slam_batches = False
        self.stride = 3
        self.factor = int(3 / self.stride)

        self.smpl_pred_files = sorted(
            [f for f in Path(smpl_pred_dir).rglob("*.npz") if f.is_file()],
            key=lambda f: (
                f.parts[-3], self.extract_number(f.parts[-2]), f.name
            )
        )
        self.smpl_sanity_check()

        # Compute how many valid segments we can extract
        self.max_segments = len(self.smpl_pred_files)

        if smpl_gt_dir is not None:
            self.smpl_gt_files = [Path(Path(smpl_gt_dir) / Path(f.parts[-2]) / "fixed_smplx.npz") for f in self.smpl_pred_files]
            assert all(
                Path(*pred.parts[-4:-1]) == Path(*gt.parts[-4:-1])
                    for pred, gt in zip(self.smpl_pred_files, self.smpl_gt_files)
                ), "Some predicted and ground truth paths don't match."

            for i, arr in enumerate(self.smpl_gt_files):
                arr = np.load(arr)
                if arr["root_orient"].shape[0] != 150:
                    print(f'Array at index {i} has shape {arr["root_orient"].shape}')
                    self.max_segments = i
                    break
            
            # import ipdb; ipdb.set_trace()    
        if self.use_slam_batches:
            # Get all files matching "batch_*.npz" in the folder
            slam_pred_dir = Path(self.slam_pred_dir)
            batch_files = sorted(slam_pred_dir.glob("batch_*.npz"))
            # Load all matched files
            self.slam_pred = self.concat_batches(batch_files)
            self.sanity_check()
        else:
            # Make slam_pred immutable with dict()
            self.slam_pred = dict(np.load(Path(slam_pred_dir) / "pred_Pelvis.npz", allow_pickle = True))
            self.sanity_check()

        if self.smpl_gt_files:
            self.smpl_gt_files = self.smpl_gt_files[:self.max_segments]
        self.smpl_pred_files = self.smpl_pred_files[:self.max_segments]
        end_idx = self.max_segments * self.segment_len * self.factor
        # import ipdb; ipdb.set_trace()

        # self.slam_pred["positions_xyz"] = self.slam_pred["positions_xyz"][:end_idx:self.factor]
        # self.slam_pred["orientations_quat_wxyz"] = self.slam_pred["orientations_quat_wxyz"][:end_idx:self.factor]

        self.slam_pred["positions_xyz"] = self.slam_pred["positions_xyz"][:end_idx:self.factor]
        self.slam_pred["orientations_quat_wxyz"] = self.slam_pred["orientations_quat_wxyz"][:end_idx:self.factor]




        # print(f'SLAM contains {self.slam_pred["positions_xyz"].shape}')
        # print(f"pred contains {len(self.smpl_pred_files)}")
        # print(f"gt contains {len(self.smpl_gt_files)}")
    
    def smpl_sanity_check(self):
        # Extract the sequence numbers (e.g., "0", "1", "2" from s1/0, s1/1, s1/2)
        seq_nums = [self.extract_number(f.parts[-2]) for f in self.smpl_pred_files]
        print(seq_nums)

        # Check for contiguity
        expected = list(range(min(seq_nums), max(seq_nums) + 1))
        print(expected)
        if seq_nums != expected:
            missing = sorted(set(expected) - set(seq_nums))
            raise ValueError(f"Missing sequence numbers: {missing}")


    def sanity_check(self):
        EPS = 1e-4  # “near zero” threshold
        bad_segments = []
        for i in range(143):
            start = i * self.segment_len
            end   = start + self.segment_len
            seg   = self.slam_pred["positions_xyz"][start:end]        # shape (segment_len, 3)

            # if i > 0:
            #     from slam_ego_action.utils.vis import plot_traj
            #     plot_traj(seg)

            if seg.size == 0:
                bad_segments.append((i, "empty"))
                continue

            norms = np.linalg.norm(seg, axis=1)
            if np.all(norms < EPS):
                bad_segments.append((i, "all-zero"))
            elif np.any(norms < EPS):
                bad_segments.append((i, "some-zero"))

        print(len(bad_segments))
    

    def concat_batches(self, batch_files):
        # Initialize a dictionary to hold combined data
        combined = {}

        for f in batch_files:
            data = dict(np.load(f, allow_pickle=True))
            for key, val in data.items():
                if key not in combined:
                    combined[key] = [val]
                else:
                    combined[key].append(val)

        # Stack or concatenate per key as needed
        for key in combined:
            combined[key] = np.concatenate(combined[key], axis=0)  # or np.stack if shapes align

        return combined


    def __len__(self):
        max_segments = len(self.slam_pred["positions_xyz"]) // self.segment_len
        # import ipdb; ipdb.set_trace()
        return min(self.max_segments, max_segments)
        # return self.max_segments
        

    def __getitem__(self, idx):
        smpl_pred = np.load(self.smpl_pred_files[idx], allow_pickle=True)
        # print(self.smpl_pred_files[idx])

        start = idx * self.segment_len
        slam_pred_data = {}
        slam_pred_data["positions_xyz"] = self.slam_pred["positions_xyz"][start:start + self.segment_len]
        slam_pred_data["orientations_quat_wxyz"] = self.slam_pred["orientations_quat_wxyz"][start:start + self.segment_len]

        if self.transform:
            translation = self.transform(translation)

        data = {
            "smpl_pred": smpl_pred,
            "slam_pred": slam_pred_data,
            "path": str(self.smpl_pred_files[idx])
        }

        if self.smpl_gt_files:
            smpl_gt = np.load(self.smpl_gt_files[idx], allow_pickle=True)
            smpl_gt = {k: v for k, v in smpl_gt.items() if k != "gender"}

            data["smpl_gt"] = smpl_gt
            data["smpl_gt"]["poses"] = data["smpl_gt"]["poses"][::3]
            data["smpl_gt"]["root_orient"] = data["smpl_gt"]["root_orient"][::3]
            data["smpl_gt"]["trans"] = data["smpl_gt"]["trans"][::3]
        # import ipdb; ipdb.set_trace()


        return data

    def extract_number(self, s):
        match = re.search(r"\d+", s)
        return int(match.group()) if match else -1

    
    def fix_quaternion_signs(self,quats):
        # Ensure quats are (N, 4) in (x, y, z, w) format
        fixed_quats = [quats[0]]
        for i in range(1, len(quats)):
            if np.dot(fixed_quats[-1], quats[i]) < 0:
                fixed_quats.append(-quats[i])  # Flip sign to match previous
            else:
                fixed_quats.append(quats[i])
        return np.stack(fixed_quats)

    
    def align_coordinates_old(self, slam_pred):
        # T_slam_to_smpl = np.array([
        #     [ -1,  0,  0],   # X stays X
        #     [ 0,  0,  0],   # Z becomes Y
        #     [ 0, 0,  -1]    # -Y becomes Z
        # ])
        T_slam_to_smpl = np.array([
            [ -1,  0,  0],   # X stays X
            [ 0,  0, -1],   # Z becomes Y
            [ 0, -1,  0]    # -Y becomes Z
        ])

        if slam_pred.shape[-1] == 3:
            return (T_slam_to_smpl @ slam_pred.T).T
            # return slam_pred @ T_slam_to_smpl.T  # Apply transformation

        # import ipdb; ipdb.set_trace()

        if slam_pred.shape[-1] == 4:
            # Reorder to [x, y, z, w] for scipy
            quats_xyzw = slam_pred[:, [1, 2, 3, 0]]
            slam_rot =  R.from_quat(quats_xyzw).as_matrix()
            
            # rot = R.from_matrix(T_slam_to_smpl)
            # Compose rotations
            # aligned_rot = rot * slam_rot # (N Rotation objects)
            # Apply T @ R @ T.T to each rotation matrix
            T_slam_to_smpl = R.from_matrix(T_slam_to_smpl).as_matrix()
            # aligned_mats = slam_rot @ T_slam_to_smpl
            # aligned_mats = T_slam_to_smpl @ slam_rot @ T_slam_to_smpl.T  # shape (N, 3, 3)
            # aligned_mats = np.einsum('ij,njk,kl->nil', T_slam_to_smpl, slam_rot, T_slam_to_smpl.T)
            aligned_mats = np.einsum('ij,njk->nik', T_slam_to_smpl, slam_rot)



            # Convert back to rotvec or any form you want
            # aligned_rot = R.from_matrix(aligned_mats).as_quat()
            # # aligned_rot /= np.linalg.norm(aligned_rot)
            # # aligned_rot = np.concatenate([aligned_rot[:, 3:4], aligned_rot[:, :3]], axis=1)
            # aligned_rot = aligned_rot[:, [3, 0, 1, 2]]

            # return aligned_rot

            aligned_rot = R.from_matrix(aligned_mats)
            axis_angle = aligned_rot.as_rotvec()
            return axis_angle

        
    def align_coordinates(self, slam_rot, slam_xyz):
        # Reorder to [x, y, z, w] for scipy
        # Step 3: Global alignment rotation (example: Z-up → Y-up)
        # import ipdb; ipdb.set_trace()
        # R_align = np.array([
        #     [1, 0, 0],
        #     [0, 0, -1],
        #     [0, 1, 0]
        # ])  # shape (3, 3)
        R_align = np.array([
            [0, 0, -1],
            [0, 1, 0],
            [-1, 0, 0]
        ])  # shape (3, 3)

        R_align_2 = np.array([
            [-1, 0, 0],
            [0, 0, -1],
            [0, -1, 0]
        ])  # shape (3, 3)

        # R_align_2 = np.array([
        #     [-1, 0, 0],
        #     [0, 1, 0],
        #     [0, 0, -1]
        # ])
        if slam_rot.shape[-1] == 4:
            quats_xyzw = slam_rot[:, [1, 2, 3, 0]]
            slam_rot =  R.from_quat(quats_xyzw).as_matrix()
        else:
            slam_rot = R.from_rotvec(slam_rot).as_matrix()
        R_cw = np.transpose(slam_rot, (0, 2, 1))  # same as .inv() for each 3x3
        # Step 2: Invert translation
        # t_cw = -np.einsum('nij,nj->ni', R_cw, slam_xyz)  # shape (7250, 3)
        # Step 4: Change basis of rotation and translation
        # Apply R_cw' = A * R_cw * A^T
        # R_cw_aligned = np.einsum('ij,njk,kl->nil', R_align, slam_rot, R_align.T)

        # Apply global alignment: R_cw_aligned = R_align @ R_cw
        # R_cw_aligned = np.einsum('nij,jk->nik', slam_rot, R_align)

        R_cw_aligned = np.einsum('ij,njk->nik', R_align_2, slam_rot)

        # R_cw_aligned = np.einsum('ij,njk->nik', R_align_2, R_cw_aligned)
        # R_cw_aligned = np.einsum('nij,jk->nik', R_cw_aligned, R_align)



        # Apply alignment to translation: t_cw_aligned = R_align @ t_cw
        # t_cw_aligned = (R_align @ t_cw.T).T

        # Step 4: Convert rotation matrices to axis-angle (for SMPL global_orient)
        rotvecs = R.from_matrix(R_cw_aligned).as_rotvec()  # shape (7250, 3)

        # Resulting SMPL inputs:
        # smpl_global_orient = rotvecs       # shape (7250, 3)
        # smpl_translation = t_cw_aligned    # shape (7250, 3)

        # R_wc = np.transpose(R_cw_aligned, (0, 2, 1))
        # t_wc = -np.einsum('nij,nj->ni', R_wc, t_cw_aligned)
        # return R.from_matrix(R_wc).as_rotvec() , t_wc

        # return rotvecs , t_wc
        t_wc_aligned = (R_align_2 @ slam_xyz.T).T

        # import ipdb; ipdb.set_trace()

        return R.from_matrix(R_cw_aligned).as_rotvec(), t_wc_aligned
        # return R.from_matrix(R_cw_aligned).as_rotvec(), slam_xyz
        # return R.from_matrix(slam_rot).as_rotvec(), slam_xyz
        # return R.from_matrix(R_cw).as_rotvec(), slam_xyz
            
    
    def align_slam_rotations_to_smpl(self, smpl_root_aa, slam_root_quat_wxyz):
        """
        smpl_root_aa: (n, 3) axis-angle SMPL root orientations
        slam_root_quat_wxyz: (n, 4) SLAM quaternions in wxyz format
        """

        # Get alignment rotation: R_align = R_smpl_0 * inv(R_slam_0)
        R_align = R.from_rotvec(smpl_root_aa[0][0]) * R.from_rotvec(slam_root_quat_wxyz[0]).inv()
        # R_align = R.from_rotvec(slam_root_quat_wxyz[0]) * R.from_rotvec(smpl_root_aa[0][0]).inv()

        # import ipdb; ipdb.set_trace()

        # Apply alignment: aligned_slam[t] = R_align * slam[t]
        # slam_aligned_rots = R_align * slam_rots

        # Convert to axis-angle
        # slam_aligned_aa = slam_aligned_rots.as_rotvec()

        # return slam_aligned_aa
        return R_align

    def save_aligned_results(
        self, 
        file_path: int, 
        aligned_translation: np.ndarray, 
        root_orient_aa: np.ndarray,
        correct_rot: bool,
        save_path_prefix: Path
    ):
        # file_idx = batch_idx
        # file_path = self.smpl_pred_files[file_idx]
        data = dict(np.load(file_path, allow_pickle=True))

        data["translation"] = aligned_translation.astype(np.float32)
        # data["root_ori_aa"] = root_orient_aa.astype(np.float32)
        # import ipdb; ipdb.set_trace()
        if correct_rot:
            data["root_ori_aa"] = root_orient_aa.astype(np.float32)

        file_path = Path(file_path)
        tail_path = Path(*file_path.parts[-4:])
        save_path = save_path_prefix / tail_path

        os.makedirs(save_path.parent, exist_ok=True)
        np.savez(save_path, **data)



if __name__ == "__main__":
    slam_pred_dir = "reconstructions/experiments_full/batch_size_1500/subject001/s1/Pelvis_anonymized/"
    smpl_pred_dir = "data_dir/test_labeled_data_person_0.8"
    dataset = SlamEgoActionDataset(slam_pred_dir = slam_pred_dir, smpl_pred_dir = smpl_pred_dir)
    loader = DataLoader(dataset, batch_size=10, shuffle=False, drop_last=False)
    # print(loader)

    for index, batch in enumerate(loader):

        if index > 1:
            break
        
