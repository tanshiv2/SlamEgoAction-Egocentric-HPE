import pickle
from typing import Any, Callable

import lightning
import torch
from lightning.pytorch.utilities.types import EVAL_DATALOADERS
from torch.utils.data import DataLoader

from egoaction.dataloading.dataset import BabelDataset
from egoaction.dataloading.pred_dataset import PredDataset


class BabelDataModule(lightning.LightningDataModule):
    def __init__(self, config, transforms_image_gpu: Callable = None):
        super().__init__()
        self.config = config
        self.train_set = None
        self.val_set = None
        self.test_set = None
        self.transform_image_gpu = transforms_image_gpu

    def get_samples_per_class(self):
        with open(self.config.data_config.train_data, 'rb') as f:
            train_split = pickle.load(f)

        samples_per_cls = [0] * self.config.data_config.num_classes
        for label in train_split['Y1']:
            samples_per_cls[int(label)] += 1
        return samples_per_cls

    def setup(self, stage=None):
        if stage == 'fit' or stage is None:
            with open(self.config.data_config.train_data, 'rb') as f:
                train_split = pickle.load(f)

            with open(self.config.data_config.val_data, 'rb') as f:
                val_split = pickle.load(f)

            self.train_set = BabelDataset(
                label_idx=train_split,
                n_classes=self.config.data_config.num_classes,
                dataset_roots=self.config.data_config.dataset_roots,
                airsim_rec_roots=self.config.data_config.airsim_rec_folder_base,
                smpl_roots=self.config.data_config.smplx_files_root,
                hdf5=self.config.data_config.hdf5,
                list_of_views=self.config.data_config.list_of_views,
                image_size=self.config.data_config.image_size,
                subsample=self.config.data_config.subsample_factor,
                transform=None,
                load_airsim_rec=self.config.data_config.load_airsim_rec,
            )
            # Uncomment to use a subset of the dataset for training
            # indices = torch.arange(500)
            # self.train_set = Subset(self.train_set, indices)

            self.val_set = BabelDataset(
                label_idx=val_split,
                n_classes=self.config.data_config.num_classes,
                dataset_roots=self.config.data_config.dataset_roots,
                airsim_rec_roots=self.config.data_config.airsim_rec_folder_base,
                smpl_roots=self.config.data_config.smplx_files_root,
                hdf5=self.config.data_config.hdf5,
                list_of_views=self.config.data_config.list_of_views,
                image_size=self.config.data_config.image_size,
                subsample=self.config.data_config.subsample_factor,
                transform=None,
                load_airsim_rec=self.config.data_config.load_airsim_rec,

            )
        elif stage == "predict":
            self.pred_set = PredDataset(
                dataset_root=self.config.data_config.pred_data,
                list_of_views=self.config.data_config.list_of_views,
                transform=None,
                image_size=self.config.data_config.image_size,
                subsample=self.config.data_config.subsample_factor,
            )
        elif stage == "test" and self.config.data_config.test_data :
            with open(self.config.data_config.test_data, 'rb') as f:
                test_split = pickle.load(f)

            self.test_set = BabelDataset(
                label_idx=test_split,
                n_classes=self.config.data_config.num_classes,
                dataset_roots=self.config.data_config.dataset_roots,
                airsim_rec_roots=self.config.data_config.airsim_rec_folder_base,
                smpl_roots=self.config.data_config.smplx_files_root,
                hdf5=self.config.data_config.hdf5,
                list_of_views=self.config.data_config.list_of_views,
                image_size=self.config.data_config.image_size,
                subsample=self.config.data_config.subsample_factor,
                transform=None,
                load_airsim_rec=self.config.data_config.load_airsim_rec,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.config.batch_size,
            num_workers=self.config.data_config.num_workers,
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=1,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.config.batch_size,
            num_workers=self.config.data_config.num_workers,
            shuffle=False,
            drop_last=True,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=1,
        )

    def test_dataloader(self):
        if self.test_set is None:
            return None
        return DataLoader(
            self.test_set,
            batch_size=self.config.batch_size,
            num_workers=self.config.data_config.num_workers,
            shuffle=False,
            drop_last=True,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=1,
        )

    def predict_dataloader(self) -> EVAL_DATALOADERS:
        return DataLoader(
            self.pred_set,
            batch_size=1,
            num_workers=self.config.data_config.num_workers,
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=1,
        )
    def find_first_positive(self, tensor, row=1, col=1):
        # Extract the slice along the first axis at the specified row and column
        slice_1d = torch.sum(tensor, dim=(0, 2, 3))

        # Create a mask for elements greater than 0
        mask = (slice_1d == 0).float()

        # Check if there's any element greater than 0
        if mask.any():
            # Find the index of the first True in the mask
            return torch.argmax(mask).item()
        else:
            # Return -1 if no element is greater than 0
            return -1

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        # Do gpu transforms
        if "images" in batch and self.transform_image_gpu is not None:
            for k, v in batch["images"].items():
                for i in range(v.shape[0]):
                    video_length = batch["video_length"][i]
                    video = v[i, :, :video_length] / 255.0  # (C, T, H, W)
                    video = video.permute(1, 0, 2, 3)  # C T H W to T C H W

                    video = self.transform_image_gpu(video)
                    video = video.permute(1, 0, 2, 3)

                    batch["images"][k][i, :, :video_length] = video  # (C, T, H, W)
        return batch
