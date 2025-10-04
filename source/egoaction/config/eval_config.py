from dataclasses import dataclass, field
from pathlib import Path
from typing import Union, List, Optional

from egoaction.config.base_config import PrintableConfig


@dataclass
class EvalConfig(PrintableConfig):
    checkpoint_path: Path = Path()
    """path to the models checkpoint directory. From that it loads the config and the model checkpoint"""

    test_data: Path = Path()
    """path to the test data"""

    device: Union[List[int], int] = -1
    """Device to test the model on"""

    real_data: bool = False
    """If true, the eval data is real."""

    log_video_rate: int = 250
    """Rate at which to log videos. If 0 no videos will be logged"""

    load_eval_config: Optional[Path] = Path()
    """path to a eval config file. If provided the config will be loaded from this file ow from args"""

    smpl_root: Optional[List[Path]] = field(default_factory=lambda: [
        Path(r""),
    ])
    """path to the smpl files. . Should be set if evaluating on a different set"""

    video_path: Optional[List[Path]] = field(default_factory=lambda: [
        Path(r""),
    ])
    """path to the video folder. Should be set if evaluating on a different set"""

    airsim_rec_path: Optional[List[Path]] = field(default_factory=lambda: [
        Path(r""),
    ])
    """path to the video folder. Should be set if evaluating on a different set"""
