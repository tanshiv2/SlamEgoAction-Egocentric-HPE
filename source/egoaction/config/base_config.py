from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, List


class PrintableConfig:
    """Printable Config defining str function"""

    def __str__(self):
        lines = [self.__class__.__name__ + ":"]
        for key, val in vars(self).items():
            if isinstance(val, Tuple):
                flattened_val = "["
                for item in val:
                    flattened_val += str(item) + "\n"
                flattened_val = flattened_val.rstrip("\n")
                val = flattened_val + "]"
            lines += f"{key}: {str(val)}".split("\n")
        return "\n    ".join(lines)


@dataclass
class DataConfig(PrintableConfig):
    """Data Config - defines data parameters"""

    num_classes: int = 60

    train_data: Path = Path()

    val_data: Path = Path()

    test_data: Optional[Path] = None

    pred_data: Optional[Path] = None

    fast_dataset_roots: List[Path] = field(default_factory=lambda: [
        Path(r""),
    ])

    dataset_roots: List[Path] = field(default_factory=lambda: [
        Path(r"data_dir/egosimreal"),
    ])

    airsim_rec_folder_base: List[Path] = field(default_factory=lambda: [
        Path(r""),
    ])

    smplx_files_root: List[Path] = field(default_factory=lambda: [
        Path(r""),
    ])

    hdf5: bool = True
    """is the dataset hdf5"""

    load_airsim_rec: bool = True

    list_of_views: List[str] = field(default_factory=lambda: ["socket1", "socket2", "socket3"])

    image_size: Tuple[int, int] = (224, 224)

    subsample_factor: int = 1

    frames_per_clip: int = 150

    num_workers: int = 1
