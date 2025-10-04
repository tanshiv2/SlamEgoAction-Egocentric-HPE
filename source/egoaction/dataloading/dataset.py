import pickle
import random
import time
import traceback
from pathlib import Path
from typing import List, Dict, Callable, Optional, Tuple, Any
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import cv2
import h5py
# import line_profiler
# import lovely_tensors as lt
import pandas as pd
import plotly.express as px
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import torchvision.io as io

from egoaction.utils.rotations import *
# from preprocessing.BABEL.action_recognition.data_gen.SCALE_FACTORS import SCALE_FACTORS

# SCALE_FACTORS = {k.replace(" ", "_"): v for k, v in SCALE_FACTORS.items()}

# lt.monkey_patch()

DESIRED_JOINT_NAMES = ["pelvis", "head", "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                       "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
                       "right_ankle"]


def load_images_from_video(video_path, max_sequence_length, subsample=1):
    cap = cv2.VideoCapture(str(video_path))
    ret, frame = cap.read()
    # 224, 224, 3
    video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if video_total_frames > max_sequence_length:
        pass
        # print(f"Warning: More than {max_sequence_length} frames found ({video_total_frames}) in the raw video. Only using the first {max_sequence_length}.")

    if frame is None:
        print(f"Error: No frames found in video {video_path}")
        return torch.zeros((3, max_sequence_length, 224, 224)), 0
    frames = np.zeros((max_sequence_length, 224, 224, 3), dtype=np.uint8)

    frames[0] = frame
    counter = 1
    index = 1
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if counter % subsample == 0:
            # Calculate the index for the frame to be stored
            index = counter // subsample
            if index < max_sequence_length:
                frames[index] = frame
            else:
                # print(f"Warning: More than {max_sequence_length} frames found. Only using the first {max_sequence_length}.")
                break

        counter += 1

    cap.release()
    frames = torch.from_numpy(frames)
    frames = frames.permute(3, 0, 1, 2).float()  # CTHW
    return frames, index + 1  # CTHW


class BabelDataset(Dataset):
    def __init__(self, label_idx: Dict[str, List], n_classes: int,
                 dataset_roots: List[Path],
                 airsim_rec_roots: List[Path],
                 smpl_roots: List[Path],
                 list_of_views: List[str],
                 transform: Optional[Callable] = None, image_size: Tuple[int, int] = (224, 244),
                 subsample: Optional[int] = None,
                 hdf5: bool = False,
                 load_airsim_rec: bool = True):
        """
        Args:
            label_idx (dict): Dictionary containing dataset information.
            dataset_roots (list of str): Paths to the roots of the dataset images.
            list_of_views (list of str): List of strings corresponding to views settings for `get_images`.
            transform (callable, optional): Optional transform to be applied on a sample.
            subsample (int, optional): Interval for subsampling frames.
        """
        self.hdf5 = hdf5

        if len(dataset_roots) != len(airsim_rec_roots):
            raise ValueError("The number of dataset roots and airsim rec roots must be the same")

        try:
            if load_airsim_rec:
                label_idx = self.filter_dataset(label_idx, dataset_roots[0])
        except:
            print(f"Error filtering dataset {dataset_roots[0]}")
            traceback.print_exc()
        self.label_idx = label_idx
        self.dataset_roots = dataset_roots
        self.airsim_rec_roots = airsim_rec_roots
        self.smpl_roots = smpl_roots
        self.list_of_views = list_of_views
        self.transform = transform
        self.subsample = subsample
        self.n_classes = n_classes
        self.image_size = image_size
        self.load_airsim_rec = load_airsim_rec

    def filter_dataset(self, label_idx: Dict[str, List], dataset_root: Path) -> Dict[str, List]:
        """
        Filters the dataset to only contain data from the specified dataset roots.

        Args:
            label_idx (dict): Dictionary containing dataset information.
            dataset_root: Paths to the roots of the dataset images.

        Returns:
            dict: Dictionary containing the filtered dataset information.
        """
        print("ATTENTION: Filtering dataset to only contain data that exists as images.")
        path_set = set()
        if self.hdf5:
            for hdf_file in tqdm(dataset_root.rglob("*.hdf5"), desc="Datasets"):
                with h5py.File(hdf_file, 'r', libver="latest") as f:
                    for participant in tqdm(f, desc=f"Participants{hdf_file}", leave=False):
                        # if "KIT" in hdf_file.stem and (participant == "572" or participant == "551"):
                        if "KIT" in hdf_file.stem:
                            continue
                        for sequence in f[participant]:
                            path_set.add(f"{hdf_file.stem}/{participant}/{sequence}")
        else:
            for dataset_path in dataset_root.iterdir():
                for participant in tqdm(dataset_path.iterdir(), desc="Participants"):
                    for sequence in participant.iterdir():
                        for segment in sequence.iterdir():
                            seg = str(segment.relative_to(dataset_root).as_posix())
                            if "hamada" in seg:
                                continue
                            if "Experiment3_subject1347_wash_leg_position_smallcircles_02" in seg:
                                continue

                            if "4b2dc30d-4fbe-4e30-bc58-186a5bd206c2" in seg:
                                continue

                            # if "ACCAD" not in seg:
                            #     continue

                            path_set.add(str(segment.relative_to(dataset_root).as_posix()))

        filter_indices = []
        for i, (path, segment, chunk) in enumerate(
                zip(label_idx['amass_path'], label_idx["seg_id"], label_idx['chunk_n'])):
            if chunk > 0:
                suffix = f"_chunk{chunk:02d}"
            else:
                suffix = ""
            path = path + "/" + segment + suffix
            if path in path_set:
                filter_indices.append(i)

        # Filter all lists in the dictionary based on these indices
        len_before = len(label_idx['amass_path'])
        filtered_label_idx = {k: [v[i] for i in filter_indices] for k, v in label_idx.items()}
        len_after = len(filtered_label_idx['amass_path'])

        print(f"Filtered dataset from {len_before} to {len_after} samples.")

        return filtered_label_idx

    def samples_per_cls(self):
        samples_per_cls = [0] * self.n_classes
        for label in self.label_idx['Y1']:
            samples_per_cls[int(label)] += 1
        return samples_per_cls

    # @line_profiler.profile
    def get_images_and_poses(self, render_data_root: Path, airsim_rec_root: Path, smpl_root: Path, sequence_path: str, segment_id: str,
                             chunk_id: int,
                             start_s: float, end_s: float) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Gets the images and poses (ego skeleton) for a given segment. Only includes images and poses for the specified views.

        Args:
            images_root (str): Path to the root of the dataset images.
            sequence_path (str): Path to the segment.
            start_s (float): Start time of the segment.
            end_s (float): End time of the segment.
            list_of_views (list of str): List of strings corresponding to views settings for `get_images`.
            subsample (int, optional): Interval for subsampling frames.

        Returns:
            dict: Dictionary containing images and poses for the segment.
            images (dict): Dictionary containing images for each view.
            view_poses (dict): Dictionary containing poses for each view.
            joint_poses (dict): Dictionary containing poses for each joint.

        """
        time_a = time.time()

        # subsample
        subsample = 1 if self.subsample is None else self.subsample
        self.max_sequence_length = int(30 / subsample * 5)

        if chunk_id != 0:
            segment_id = f"{segment_id}_chunk{chunk_id:02d}"

        airsim_rec_path = Path(airsim_rec_root) / sequence_path / segment_id
        render_data_root = Path(render_data_root) / sequence_path

        # load csv with pandas
        random_start = 0  # np.random.randint(0, subsample)
        if self.load_airsim_rec:
            try:
                airsim_rec = pd.read_csv(airsim_rec_path / 'airsim_rec.csv', sep=",", engine="pyarrow")
            except:
                print(f"Error reading {airsim_rec_path / 'airsim_rec.csv'}")
                # print stacktrace
                traceback.print_exc()
                # creturn dummy data
                data = {
                    'images': {view: torch.zeros((3, self.max_sequence_length, 224, 224)) for view in self.list_of_views},
                    'video_length': 0,
                    'camera_poses': {view: {"pos": torch.zeros(self.max_sequence_length, 3),
                                            "orientation": torch.zeros(self.max_sequence_length, 4)} for view in
                                     self.list_of_views},
                    'skeleton': {joint: {"pos": torch.zeros(self.max_sequence_length, 3),
                                         "orientation": torch.zeros(self.max_sequence_length, 4)} for joint in
                                 DESIRED_JOINT_NAMES}
                }
                return data

            # vehicle name of character
            seq_path_split = sequence_path.split("/")
            vehicle_name = seq_path_split[-3] + "#" + seq_path_split[-2]

            airsim_rec = airsim_rec[airsim_rec['VehicleName'] == vehicle_name]
            airsim_rec = airsim_rec[airsim_rec["TimeStampAnimationS"] >= start_s]
            airsim_rec = airsim_rec[airsim_rec["TimeStampAnimationS"] < end_s]

            # subsample
            airsim_rec = airsim_rec.iloc[random_start::subsample]

            # some eyes japanese participants have 2x recording rate. Thus we subsample again
            key_name = airsim_rec_path.parent.parent.name.replace("_",
                                                                  "") + "/" + airsim_rec_path.parent.name + "/" + airsim_rec_path.name.replace(
                "stageii", "poses")
            if key_name in SCALE_FACTORS and SCALE_FACTORS[key_name] >= 2:
                airsim_rec = airsim_rec.iloc[::int(SCALE_FACTORS[key_name])]

            # limit to max_sequence_length
            frames = len(airsim_rec)
            if frames > self.max_sequence_length:
                print(
                    f"Warning: More than {self.max_sequence_length} frames found ({frames}) in airsim_rec file: {airsim_rec_path}. Only using the first {self.max_sequence_length}.")
                airsim_rec = airsim_rec.head(self.max_sequence_length)
                frames = self.max_sequence_length

            # Get images
            image_paths = airsim_rec["ImageFile"].dropna().str.split(';').explode().tolist()

        video_representations = {}
        render_data_path = render_data_root / segment_id
        time_b = time.time()
        for view in self.list_of_views:

            # Load images for the current view
            if self.hdf5:
                raise NotImplementedError("This is not implemented yet, hdf5 files exist but are not yet used.")
            else:
                images, num_frames = load_images_from_video((render_data_path / view).with_suffix(".mp4"),
                                                            max_sequence_length=self.max_sequence_length,
                                                            subsample=subsample)


                # dummy data
                # images = torch.zeros((3, self.max_sequence_length, 224, 224))
                # num_frames = self.max_sequence_length

            # Store the loaded images as a video representation for the current view
            video_representations[view] = images

        # get the joint poses
        joint_poses = {}
        if self.load_airsim_rec:
            debug_joint_positions = []
            for i, joint_name in enumerate(DESIRED_JOINT_NAMES):
                pos_column_names = [f"POS_X_{joint_name}", f"POS_Y_{joint_name}", f"POS_Z_{joint_name}"]
                orientation_columns_names = [f"Q_W_{joint_name}", f"Q_X_{joint_name}", f"Q_Y_{joint_name}",
                                             f"Q_Z_{joint_name}"]

                # zero pad the data and transform to torch tensor
                pos_columns = torch.from_numpy(airsim_rec[pos_column_names].to_numpy()) / 100.0
                pos_columns = unreal_joint_pos_to_right_handed(pos_columns)
                pos_columns = torch.cat(
                    [pos_columns, torch.zeros(self.max_sequence_length - frames, pos_columns.shape[1])])

                orientation_columns = torch.from_numpy(airsim_rec[orientation_columns_names].to_numpy())
                orientation_columns = unreal_joint_quat_to_right_handed(orientation_columns)
                orientation_columns = torch.cat([orientation_columns, torch.zeros(self.max_sequence_length - frames,
                                                                                  orientation_columns.shape[
                                                                                      1])])
                if i == 0:
                    first_joint_pos = pos_columns[0, :]
                    first_joint_orientation = orientation_columns[0, :]
                    debug_joint_positions.append(pos_columns.clone() - first_joint_pos)

                # normalize positions
                pos_columns = pos_columns - first_joint_pos
                pos_columns = rotate_points_by_quaternion(pos_columns, inverse_quaternion(first_joint_orientation))
                orientation_columns = quat_mul(inverse_quaternion(first_joint_orientation), orientation_columns)

                # rotate such that x is forward, y is left and z is up
                y_90_quat = torch.tensor([np.sin(np.pi / 4), -np.sin(np.pi / 4), 0.0, 0.0])
                pos_columns = rotate_points_by_quaternion(pos_columns, y_90_quat)
                orientation_columns = quat_mul(y_90_quat, orientation_columns)

                joint_poses[joint_name] = {
                    "pos": pos_columns,
                    "orientation": orientation_columns
                }

        # v = Viewer()
        # v.scene.add(SMPLSequence.t_pose())
        # v.run()

        time_c = time.time()
        view_poses = {}
        debug_positions = []
        direction_vecs = []
        if self.load_airsim_rec:
            for i, view in enumerate(self.list_of_views):
                num = view[-1]

                # get columns POX_X_CAM{num} POX_Y_CAM{num} POX_Z_CAM{num}, Q_X_CAM{num} Q_Y_CAM{num} Q_Z_CAM{num} Q_W_CAM{num}
                pos_columns = [f"POS_X_CAM{num}", f"POS_Y_CAM{num}", f"POS_Z_CAM{num}"]
                orientation_columns = [f"Q_W_CAM{num}", f"Q_X_CAM{num}", f"Q_Y_CAM{num}", f"Q_Z_CAM{num}"]

                # if columns not exists dont insert
                if not all([col in airsim_rec.columns for col in (pos_columns + orientation_columns)]):
                    continue

                # zero pad the data and transform to torch tensor
                pos_columns = torch.from_numpy(airsim_rec[pos_columns].to_numpy()) / 100.0
                pos_columns = unreal_joint_pos_to_right_handed(pos_columns)
                pos_columns = torch.cat([pos_columns, torch.zeros(self.max_sequence_length - frames, pos_columns.shape[1])])

                orientation_columns = torch.from_numpy(airsim_rec[orientation_columns].to_numpy())
                orientation_columns = unreal_joint_quat_to_right_handed(orientation_columns)
                orientation_columns = torch.cat(
                    [orientation_columns, torch.zeros(self.max_sequence_length - frames, orientation_columns.shape[1])])

                # normalize positions
                pos_columns = pos_columns - first_joint_pos
                debug_positions.append(pos_columns.clone())

                pos_columns = rotate_points_by_quaternion(pos_columns, inverse_quaternion(first_joint_orientation))
                orientation_columns = quat_mul(inverse_quaternion(first_joint_orientation), orientation_columns)

                y_90_quat = torch.tensor([np.sin(np.pi / 4), -np.sin(np.pi / 4), 0.0, 0.0])
                pos_columns = rotate_points_by_quaternion(pos_columns, y_90_quat)
                orientation_columns = quat_mul(y_90_quat, orientation_columns)

                view_poses[view] = {
                    "pos": pos_columns,
                    "orientation": orientation_columns
                }

        time_d = time.time()


        time_e = time.time()
        # print(f"Time to load csv: {time_b - time_a}")
        # print(f"Time to load images ({frames}): {time_c - time_b}")
        # print(f"Time to load poses: {time_d - time_c}")
        # print(f"Time to load joint poses: {time_e - time_d}")
        # print(f"Time to get images and poses: {time_e - time_a}")

        smpl_poses, num_smpl_poses = self.get_smpl_poses(sequence_path, segment_id, smpl_root, random_start)

        data = {
            'images': video_representations,
            'video_length': num_frames,
            'camera_poses': view_poses,
            'skeleton': joint_poses,
            **smpl_poses
        }

        return data

    def get_smpl_poses(self, sequence_path: str, segment_id: str, smpl_root: Path, random_start_idx: int = 0):
        smpl_path = smpl_root / sequence_path / segment_id / "prediction.npz"
        # smpl_path = smpl_path.with_suffix(".npz")
        # print(smpl_path)
        if not smpl_path.exists():
            smpl_path = smpl_root / sequence_path / segment_id /"fixed_smplx.npz"
            if not smpl_path.exists():
                print(f"Error: SMPL file {smpl_path} does not exist.")
                raise FileNotFoundError(f"SMPL file {smpl_path} does not exist.")

        smpl = np.load(smpl_path, allow_pickle=True)
        # import ipdb; ipdb.set_trace()
        # print(smpl.keys())

        try:
            smpl_poses = {
                "poses": torch.Tensor(smpl['poses'][random_start_idx::self.subsample]),
                "root_orient": torch.Tensor(smpl['root_orient'][random_start_idx::self.subsample]),
                "trans": torch.Tensor(smpl["trans"][random_start_idx::self.subsample]),
                "joint_positions": torch.Tensor(smpl["joint_positions"][random_start_idx::self.subsample]),
                "poses_6d": torch.Tensor(smpl["poses_6d"][random_start_idx::self.subsample]),
            }
        except KeyError as e:
            raise KeyError(f"Error: SMPL file {smpl_path} does not contain all required keys. Keys found: ",
                           list(smpl.keys()))
        num_smpl_poses = smpl_poses["poses"].shape[0]

        # zero pad the data to self.max_sequence_length
        for key in smpl_poses:
            smpl_poses[key] = torch.cat([smpl_poses[key],
                                         torch.zeros(self.max_sequence_length - smpl_poses[key].shape[0],
                                                     *smpl_poses[key].shape[1:])])

        smpl_poses["betas"] = torch.Tensor(smpl['betas'])
        if smpl["gender"] == "male":
            smpl_poses["gender"] = 0
        elif smpl["gender"] == "female":
            smpl_poses["gender"] = 1
        else:
            smpl_poses["gender"] = 2

        return smpl_poses, num_smpl_poses

    def __len__(self) -> int:
        return len(self.label_idx['seg_id'])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        timea = time.time()
        # Randomly select an index of dataset root
        index = np.random.choice(len(self.dataset_roots))
        dataset_root = self.dataset_roots[index]
        airsim_rec_root = self.airsim_rec_roots[index]
        smpl_root = self.smpl_roots[index]

        # Extracting segment information
        amass_path = self.label_idx['amass_path'][idx]
        seg_id = self.label_idx['seg_id'][idx]
        start_s = self.label_idx['start_s'][idx]
        end_s = self.label_idx['end_s'][idx]
        chunk = self.label_idx['chunk_n'][idx]

        if chunk != 0:
            segment_id = f"{seg_id}_chunk{chunk:02d}"
        else:
            segment_id = seg_id
        airsim_rec_path = Path(airsim_rec_root) / amass_path / segment_id
        if not airsim_rec_path.exists():
            print(f"Error: AirSim recording path {airsim_rec_path} does not exist, using default")
            dataset_root = self.dataset_roots[0]
            airsim_rec_root = self.airsim_rec_roots[0]
            smpl_root = self.smpl_roots[0]

        timeb = time.time()

        # Load images for the segment
        images_and_poses = self.get_images_and_poses(dataset_root, airsim_rec_root, smpl_root, amass_path, seg_id, chunk, start_s,
                                                     end_s)
        timec = time.time()
        # If a transform is specified, apply it
        if self.transform:
            for view, video in images_and_poses['images'].items():
                raise NotImplementedError(
                    "This is not implemented as we have to apply the transform purely to the non zero non padded frames")
                images_and_poses['images'][view] = self.transform(video)

        timed = time.time()
        # Transform Yk into one-hot encoding
        Yk_one_hot = torch.zeros((self.n_classes,), dtype=torch.long)
        for i, class_id in enumerate(self.label_idx['Yk'][idx]):
            if class_id < self.n_classes:
                Yk_one_hot[class_id] = 1

        # Transform Yov
        yov = torch.zeros((self.n_classes,), dtype=torch.float)
        for i, frac in enumerate(self.label_idx['Yov'][idx]):
            if i < self.n_classes:
                yov[i] = frac  # Assuming k is the class index

        # Prepare the sample dictionary to return
        sample = {
            **images_and_poses,
            'labels': {
                'Y1': self.label_idx['Y1'][idx],
                'Yk': Yk_one_hot,
                'Yov': yov,
            },
            'metadata': {
                'seg_id': self.label_idx['seg_id'][idx],
                'anntr_id': self.label_idx['anntr_id'][idx],
                'start_s': start_s,
                'end_s': end_s,
                'amass_path': str(amass_path),
                'dataset_root': str(dataset_root)  # Including the chosen dataset root
            }
        }
        timee = time.time()

        # print(f"Time to get segment information: {timeb - timea}")
        # print(f"Time to load images and poses: {timec - timeb}")
        # print(f"Time to apply transform: {timed - timec}")
        # print(f"Time to prepare sample: {timee - timed}")
        return sample


def total_size(obj, seen=None):
    """Recursively finds size of objects in bytes."""
    import sys
    size = sys.getsizeof(obj)
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return 0
    seen.add(obj_id)

    if isinstance(obj, dict):
        size += sum([total_size(v, seen) for v in obj.values()])
        size += sum([total_size(k, seen) for k in obj.keys()])
    elif hasattr(obj, '__dict__'):
        size += total_size(obj.__dict__, seen)
    elif hasattr(obj, '__iter__') and not isinstance(obj, (str, bytes, bytearray)):
        size += sum([total_size(i, seen) for i in obj])

    # Specific case for PyTorch Tensors
    if isinstance(obj, torch.Tensor):
        size += obj.element_size() * obj.nelement()

    return size


def run_speed_test(dataloader, list_of_views, batch_size=32):
    from aitviewer.models.smpl import SMPLLayer
    from aitviewer.configuration import CONFIG as C
    C.update_conf({"smplx_models": "smpl_models/smplx/SMPLX_MALE.npz",
                   "run_animations": True,
                   "scene_fps": 15,
                   "playback_fps": 15, })

    smpl_layer = SMPLLayer(model_type="smplx", gender="male")
    dataloader_iter = iter(dataloader)
    batch = next(dataloader_iter)
    # print("Size of dict in MB: ", total_size(batch) / 1024 / 1024)
    # dataloader_iter2 = iter(dataloader2)
    # next(dataloader_iter2)
    timeb = time.time()
    time_start = time.time()
    N = 24
    total_video_lengths = 1
    # for i, batch in enumerate(dataset):
    for i, batch in enumerate(dataloader_iter):

        if isinstance(batch['video_length'], torch.Tensor):
            # print("Label: ", batch["labels"]["Y1"])
            vl = batch["video_length"][0]
            joint_positions = batch["joint_positions"][0, :vl, :22]
            smpl_angles = batch["poses"][0, :vl, 3:66]
            # animate_joints(joint_positions)
            # vis_smpl_sequence(smpl_layer, smpl_angles)
            # show_images(batch["images"]["socket2"][:, :vl])
            # show_images(batch["images"]["socket3"][:, :vl])
            print("\n\n", i, "th batch\n\n  ")
            current_length = batch['video_length']
            print("Max length in batch: ", torch.max(batch['video_length'].float()).item())
            print("mean length in batch: ", torch.mean(batch['video_length'].float()).item())
            print("lengths: ", batch["video_length"])

            # current_length += torch.sum(batch['video_length'].float())

            # total_video_lengths += current_length * len(list_of_views)
            total_video_lengths += torch.sum(batch['video_length'].float()) * len(list_of_views)
            print(f"Batch {i} ({current_length}) load took {time.time() - timeb}\n\n\n")

        timeb = time.time()
        if i >= N:
            break
    time_end = time.time()
    print("loaded", total_video_lengths, "frames", "average", total_video_lengths / N / batch_size / len(list_of_views),
          "frames per seq")
    print(
        f"Time to load {N} batches: {time_end - time_start}, average time per batch: {(time_end - time_start) / N} seconds")
    print(
        f"Average time per sample: {(time_end - time_start) / total_video_lengths} seconds; FPS: {total_video_lengths / (time_end - time_start)}")


def show_images(images):
    """torch tensor of shape C, T, H, W

    plot video with matplotlib
    """
    images = images / 255
    num_frames = images.size(1)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.axis('off')
    frame = images[0, :, 0, :, :].permute(1, 2, 0).numpy()
    im = ax.imshow(frame)

    def update(frame_idx):
        frame = images[:, frame_idx, :, :].permute(1, 2, 0).numpy()
        im.set_array(frame)
        if frame_idx == num_frames - 1:
            print("Last frame reached")
            plt.close()
        return im,

    anim = FuncAnimation(fig, update, frames=num_frames, interval=1000 / 15, blit=True, repeat=False)

    plt.show()


def vis_smpl_sequence(smpl_layer, joints):
    body_joints = smpl_layer.bm.NUM_BODY_JOINTS
    poses = joints.reshape(-1, 21 * 3)
    smpl_sequence = SMPLSequence(poses, smpl_layer)
    v = Viewer()
    v.scene.add(smpl_sequence)
    v.run()

    v.close()
    return


def animate_joints(joints, parents=None):
    """
    Creates an animated 3D visualization of joint movements over time using Plotly, with skeletal connections.
    should start with pelvis joint

    Parameters:
    - joints (numpy.ndarray): An array of shape (22, 75, 3) representing the joints sequence.
    - parents (numpy.ndarray): An array of length 75 where parents[i] gives the index of the parent joint of the i-th joint.
    """
    if parents is None:
        parents = torch.Tensor([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14,
                                16, 17, 18, 19, 15, 15, 15, 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34,
                                35, 20, 37, 38, 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52,
                                53]).long()
    # Generate a color map for each joint
    colors = px.colors.qualitative.Plotly * (joints.shape[1] // len(px.colors.qualitative.Plotly) + 1)

    frames = []
    for i in range(joints.shape[0]):
        joint_trace = go.Scatter3d(
            x=joints[i, :, 0],
            y=joints[i, :, 1],
            z=joints[i, :, 2],
            mode='markers',
            marker=dict(size=5, color=[colors[j] for j in range(joints.shape[1])])
        )

        # Prepare data for connections
        lines_x = []
        lines_y = []
        lines_z = []

        # Construct lines between joints and their parents
        for j in range(joints.shape[1]):  # Assuming the first 21 joints are relevant
            if parents[j] != -1:  # Check if the joint has a parent
                # Start point (parent joint)
                lines_x.extend([joints[i, parents[j], 0], joints[i, j, 0], None])
                lines_y.extend([joints[i, parents[j], 1], joints[i, j, 1], None])
                lines_z.extend([joints[i, parents[j], 2], joints[i, j, 2], None])

        connections_trace = go.Scatter3d(
            x=lines_x,
            y=lines_y,
            z=lines_z,
            mode='lines',
            line=dict(color='darkblue', width=2)
        )

        frames.append(go.Frame(data=[joint_trace, connections_trace], name=str(i)))

    # Initial plot setup

    fig = go.Figure(
        data=frames[0].data,
        layout=go.Layout(
            title="Animated 3D Visualization of Joints Over Time",
            scene=dict(
                xaxis=dict(title='X', range=[-2, 2]),
                yaxis=dict(title='Y', range=[-2, 2]),
                zaxis=dict(title='Z', range=[-2, 2]),
                aspectratio=dict(x=1, y=1, z=1)
            ),
            updatemenus=[{
                'type': "buttons",
                'showactive': False,
                'buttons': [
                    {
                        'label': "Play",
                        'method': "animate",
                        'args': [
                            None,
                            {"frame": {"duration": 100 / 15, "redraw": True},
                             "fromcurrent": True,
                             "transition": {"duration": 300, "easing": "quadratic-in-out"},
                             "repeat": True}
                        ]
                    },
                    {
                        'label': "Pause",
                        'method': "animate",
                        'args': [
                            [None],
                            {"frame": {"duration": 0, "redraw": False},
                             "mode": "immediate",
                             "transition": {"duration": 0}}
                        ]
                    }
                ]
            }]
        ),
        frames=frames
    )

    fig.show()


def main():

    list_of_views = ['socket1', 'socket2', 'socket3', 'socket4', 'socket5', 'socket6']  # Example views

    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # Example of downsampling via resizing
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    transform = None
    dataset = BabelDataset(dataset_split, 60,
                           dataset_roots=dataset_roots,
                           airsim_rec_roots=airsim_rec_root,
                           smpl_roots=smpl_root,
                           list_of_views=list_of_views,
                           transform=transform,
                           subsample=3,
                           image_size=(224, 224),
                           hdf5=False,
                           load_airsim_rec=False)
    

    # dataset2 = BabelDataset(dataset_split, 60,
    #                         dataset_roots=dataset_roots,
    #                         airsim_rec_roots=airsim_rec_root,
    #                         smpl_roots=smpl_root,
    #                         list_of_views=list_of_views,
    #                         transform=transform,
    #                         subsample=3,
    #                         image_size=(224, 224),
    #                         hdf5=False)

    # time_a = time.time()
    # for i, sample in enumerate(dataset):
    #     print(f"Sample {i} loaded")
    #     if i >= 100:
    #         break
    #
    # timeb = time.time()
    # print(f"Time to load 100 samples: {timeb - time_a}, average time per sample: {(timeb - time_a) / 100} seconds")
    batch_size = 12
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=True,
                            num_workers=4, prefetch_factor=1, persistent_workers=True)
    # dataloader2 = DataLoader(dataset2, batch_size=batch_size, shuffle=False, drop_last=True, pin_memory=True, num_workers=4, prefetch_factor=1, persistent_workers=True)

    # next(iter(dataloader2))

    run_speed_test(dataloader, list_of_views, batch_size=batch_size)

    # Iterate through the dataset

    # print(f"\nBatch {i} Duration {batch['metadata']['end_s'] - batch['metadata']['start_s']} "
    #       f"seconds expected frames {30*(batch['metadata']['end_s'] - batch['metadata']['start_s'])}")
    #
    # print("Actual max len", batch["video_length"].max())
    # print(batch['images'].keys())
    # for image in batch['images'].values():
    #     print(image.shape)
    #     print(image)
    #
    # print("Frames per view:", batch['video_length'])
    #
    # # Get the first key from the 'skeleton' dictionary
    # first_skeleton_key = list(batch['skeleton'].keys())[0]
    #
    # # Get the joint pose for the first key
    # first_joint_pose = batch['skeleton'][first_skeleton_key]
    #
    # # Print the shapes
    # print(f"{first_skeleton_key} pos shape: {first_joint_pose['pos'].shape}")
    # print(f"{first_skeleton_key} orientation shape: {first_joint_pose['orientation'].shape}")
    #
    # # Get the first key from the 'camera_poses' dictionary
    # first_camera_pose_key = list(batch['camera_poses'].keys())[0]
    #
    # # Get the view pose for the first key
    # first_view_pose = batch['camera_poses'][first_camera_pose_key]
    #
    # # Print the shapes
    # print(f"{first_camera_pose_key} pos shape: {first_view_pose['pos'].shape}")
    # print(f"{first_camera_pose_key} orientation shape: {first_view_pose['orientation'].shape}")


# Example usage
if __name__ == "__main__":
    main()