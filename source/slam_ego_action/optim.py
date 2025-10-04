import sys
# sys.path.append('source')
# Adds the 'source' directory to the Python path
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
from slam_ego_action.model import SlamEgoAction
from torch.utils.data import DataLoader
import tyro
from egoaction.config.eval_config import EvalConfig
from dataclasses import dataclass
import wandb
from typing import Optional


@dataclass
class Args:
    slam_gt_path: str = "data/smplx_000.npz"
    slam_output_path: str = "reconstructions/experiments/egosimreal/subject001/s1/Pelvis_anonymized_2k/pred_Pelvis.npz"
    smpl_chunks_dir: str = "labelled_test_data_path"
    save_path_prefix: str = "reconstructions/align_to_smpl"
    correct_rot: bool = True
    load_eval_config: Optional[str] = None
    smpl_gt_dir: Optional[str] = None 
    use_gt: bool = False

def main(args: Args):
    # Load EvalConfig from YAML file if provided
    if args.load_eval_config:
        print(f"Loading pre-set config from: {args.load_eval_config}")
        config_path = Path(args.load_eval_config)
        eval_config = yaml.load(config_path.read_text(), Loader=yaml.Loader)
    else:
        eval_config = EvalConfig()

    stage = "test"
    slam_ego_action = SlamEgoAction(stage, eval_config, args)
    logger = wandb.init(project="slam_ego_action", name="optim_metrics_1500", entity="tanshiv2")
    slam_ego_action.logger = logger

    slam_ego_action.optim_step(
        smpl_pred_dir=args.smpl_chunks_dir,
        slam_pred_dir=args.slam_output_path,
        smpl_gt_dir=args.smpl_gt_dir
    )

if __name__ == "__main__":
    print("CWD:", Path.cwd())
    args = tyro.cli(Args)
    main(args)