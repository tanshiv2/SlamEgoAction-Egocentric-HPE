import sys
sys.path.append('droid_slam')
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"
from scipy.spatial.transform import Rotation as R


from tqdm import tqdm
import numpy as np
import torch
import lietorch
import cv2
import os
import glob 
import time
import argparse
from pathlib import Path
import logging
import datetime
from copy import deepcopy
import torch.nn.functional as F
import pandas as pd
import re
import wandb

def calculate_velocity(T_est, time_stamps):
    velocities = []
    for i in range(1, len(T_est)):
        velocity = np.linalg.norm(T_est[i] - T_est[i-1]) / (time_stamps[i] - time_stamps[i-1])
        velocities.append(velocity)
    # print("Velocities:", velocities)

    return velocities



def calculate_avg_velocity(velocities, window_size):
    avg_velocities = []
    for i in range(len(velocities) - window_size + 1):
        avg_vel = np.mean(velocities[i:i + window_size])
        avg_velocities.append(avg_vel)
    return avg_velocities


def check_failure(T_est, time_stamps, v_thresh, window_size=10, fail_thresh_time=3.0):
    # Step 1: Calculate velocities for each frame
    velocities = calculate_velocity(T_est, time_stamps)

    # Step 2: Calculate average velocity for each sliding window
    avg_velocities = calculate_avg_velocity(velocities, window_size)

    # Step 3: Check for stationary periods (low velocity) for more than fail_thresh_time
    low_velocity_duration = 0
    failure_detected = False
    flag = 0
    save_message = None
    for i, avg_velocity in enumerate(avg_velocities):
        if avg_velocity < v_thresh:
            # low_velocity_duration += (time_stamps[i + window_size] - time_stamps[i])  # accumulate time at low velocity
            low_velocity_duration += 1
        else:
            low_velocity_duration = 0  # reset when movement is detected

        # Step 4: If low velocity duration exceeds failure threshold, flag failure
        if flag == 1:
            if low_velocity_duration <= fail_thresh_time:
                # failure_detected = False
                print(f"Failure detected: Low velocity for {local_velocity:.2f} seconds.")
                save_message = f"Failure detected: Low velocity for {local_velocity:.2f} seconds."
                local_velocity = low_velocity_duration
                flag = 0
            else:
                local_velocity = low_velocity_duration
                flag = 1  
        if flag == 0:
            if low_velocity_duration > fail_thresh_time:
                flag = 1
                failure_detected = True
                local_velocity = low_velocity_duration
                save_message = f"Failure detected: Low velocity for {local_velocity:.2f} seconds."


        if not save_message:
            save_message = ""
            # break

    return failure_detected, save_message


def get_path_length(traj):
    # Compute the differences between consecutive points
    differences = np.diff(traj.positions_xyz, axis=0)

    # Calculate the Euclidean distance for each segment
    distances = np.linalg.norm(differences, axis=1)

    # Sum all the distances to get the total trajectory length
    trajectory_length = np.sum(distances)

    print('trajectory length is ', trajectory_length)

    return trajectory_length

import numpy as np

def detect_estimation_failure(estimated_xyz, reference_xyz, threshold=10):
    """
    Checks if estimated positions are magnitudes larger than the reference.

    estimated_xyz: Nx3 numpy array of estimated (x, y, z) positions
    reference_xyz: Nx3 numpy array of ground truth (x, y, z) positions
    threshold: Factor by which estimated magnitude must exceed reference (default: 10)

    Returns:
        failure_detected (bool): True if failure is detected
        failure_indices (list): Indices where failure occurs
    """
    # Compute Euclidean norm (magnitude) for each position
    diff = estimated_xyz - reference_xyz
    # est_magnitude = np.linalg.norm(estimated_xyz, axis=1)
    # ref_magnitude = np.linalg.norm(reference_xyz, axis=1)

    norm_diff = np.linalg.norm(diff, axis=1)

    # Avoid division by zero (replace zeros with small value)
    # ref_magnitude[ref_magnitude == 0] = 1e-6

    # Compute APE Ratio
    # ape_ratios = est_magnitude / ref_magnitude

    # Find indices where estimated trajectory is magnitudes higher
    # failure_indices = np.where(ape_ratios > threshold)[0]
    failure_indices = np.where(norm_diff > 3.0)[0]

    return len(failure_indices) > 0, failure_indices


def get_subject_number(subject_str):
    match = re.search(r"subject(\d+)", subject_str)
    if match:
        return int(match.group(1))  # Convert to integer to remove leading zeros
    return None  # Return None if no match found


def save_metrics(csv_file, results):

    # Create DataFrame for new data
    new_df = pd.DataFrame(results, columns=["Subject", "Sequence","Size", "Limb", "GT_length", "Metric", "max", "mean", "median", "min", "rmse", "sse", "std", "failure_3m"])

    # Check if file exists
    if os.path.exists(csv_file):
        # Load existing data
        existing_df = pd.read_csv(csv_file)

        # if args.replace:
        #     # Remove existing rows that match the first four columns
        #     mask = ~existing_df.set_index(["Subject", "Sequence", "Size", "Position"]).index.isin(
        #         new_df.set_index(["Subject", "Sequence", "Size", "Position"]).index
        #     )
        #     existing_df = existing_df[mask]  # Keep only non-matching rows
            
        # Append new data
        updated_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        # If file doesn't exist, new data becomes the dataframe
        updated_df = new_df

    # Save updated dataframe (without writing header if file already existed)
    updated_df.to_csv(csv_file, index=False)
    print(f"metrics saved to {csv_file}")

    # Compute average errors per limb across all subjects & sequences
    # avg_errors_per_limb = updated_df.groupby(["Limb", "Metric"])[["mean", "median", "rmse"]].mean()
    # print(avg_errors_per_limb)


def concat_batches(batch_files):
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
        if key in ["trans", "root_orient"]:
            combined[key] = np.concatenate(combined[key], axis=0)  # or np.stack if shapes align

    return combined


def extract_number(s):
        match = re.search(r"\d+", s)
        return int(match.group()) if match else -1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath")
    parser.add_argument("--ground_truth")
    parser.add_argument("--weights", default="droid.pth")
    parser.add_argument("--buffer", type=int, default=1000)
    parser.add_argument("--image_size", default=[328, 584])
    parser.add_argument("--disable_vis", action="store_true")
    parser.add_argument("--batch_size", default=None, type=int)
    parser.add_argument("--frame_overlap", type=int)


    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--filter_thresh", type=float, default=1.75)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--keyframe_thresh", type=float, default=2.25)
    parser.add_argument("--frontend_thresh", type=float, default=12.0)
    parser.add_argument("--frontend_window", type=int, default=25)
    parser.add_argument("--frontend_radius", type=int, default=2)
    parser.add_argument("--frontend_nms", type=int, default=1)

    parser.add_argument("--backend_thresh", type=float, default=15.0)
    parser.add_argument("--backend_radius", type=int, default=2)
    parser.add_argument("--backend_nms", type=int, default=3)
    parser.add_argument("--upsample", action="store_true")
    parser.add_argument("--frames", default=21866)
    # parser.add_argument("--csv_file", type=str, required=True, help="Path to the CSV file (required).")
    args = parser.parse_args()

    import evo
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import file_interface
    from evo.core import sync
    import evo.main_ape as main_ape
    import evo.main_rpe as main_rpe
    from evo.core.metrics import PoseRelation
    from evo.core.units import Unit
    import copy


    exp_name = "final"
    # exp_name = "batched"

    logger = wandb.init(project="slam_ego_action", name=f"droid-metrics-{exp_name}", entity="tanshiv2")
    logger.config.update(args)
    # Initialize table outside the loop
    metrics_table = wandb.Table(columns=["Step", "Metric", "Value"])

    # create paths
    base_dir = os.path.basename(os.path.normpath(args.datapath))
    position = base_dir.split("_")[0]
    # Convert the input path to a Path object
    input_path = Path(args.datapath)

    # Extract the parts you want (e.g., 'subject001/s1/Head_2k/')
    relative_path = input_path.parts[-4:]  # ['subject001', 's1', 'frames', 'Head_2k']
    data_type = input_path.parts[-5]
    output_base = "reconstructions/"
    if args.batch_size:
        args.buffer = args.batch_size
        output_base_dir = Path(output_base, f"experiments_{exp_name}", f"batch_size_{args.batch_size}") if args.batch_size else Path(output_base, 'experiments')

    traj_path = Path(output_base_dir, *relative_path[0:2], relative_path[3])

    # import ipdb; ipdb.set_trace()

    args.traj_path = traj_path
    args.subsample_rate = 1

    data = np.load(os.path.join(traj_path, f"pred_{position}.npz"), allow_pickle=True)

    traj_est = PoseTrajectory3D(
        positions_xyz=data["positions_xyz"],
        orientations_quat_wxyz=data["orientations_quat_wxyz"],
        timestamps=data["timestamps"])
    
    # Compute differences between consecutive positions
    diffs = np.linalg.norm(np.diff(traj_est.positions_xyz, axis=0), axis=1)

    # Find timestamps where positions don't change (diff = 0)
    failure_timestamps = np.where(diffs == 0)[0] + 1  # +1 because diff is between frames
    print(failure_timestamps)

    
    print(f'traj_est has {traj_est.timestamps.shape} frames ')

    #TODO: get GT file and check
    smpl_gt_files = sorted(
        [f for f in Path(args.ground_truth).rglob("fixed_smplx.npz") if f.is_file()],
        key=lambda f: (
            f.parts[-3], extract_number(f.parts[-2]), f.name
        ))


    for i, arr in enumerate(smpl_gt_files):
        arr = np.load(arr)
        if arr["root_orient"].shape[0] != 150:
            print(f'Array at index {i} has shape {arr["root_orient"].shape}')
            max_segments = i
            break
    
    gt = concat_batches(smpl_gt_files[:max_segments])

    final_size = int(gt["trans"][::args.subsample_rate].shape[0])
    
    traj_ref = PoseTrajectory3D(
        positions_xyz=gt["trans"][::args.subsample_rate],
        orientations_quat_wxyz=data["orientations_quat_wxyz"][:final_size],
        timestamps=data["timestamps"][:final_size])

    # import ipdb; ipdb.set_trace()


    
    import copy
    # traj_ref = file_interface.read_tum_trajectory_file(gt_file)
    traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)
    traj_est_use = copy.deepcopy(traj_est)

    print(f'traj_est has {traj_est.timestamps.shape} frames ')
    size = traj_est.timestamps.shape[0]
    results = []
    subject = get_subject_number(relative_path[0])
    gt_length = get_path_length(traj_ref)


    # org_traj_est = deepcopy(traj_est)
    ape_trans_result = main_ape.ape(traj_ref, traj_est_use, est_name='traj', 
                                pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)

    try:
        from evo.common_ape_rpe import plot_result
        args.plot = False
        args.plot_mode = "xyz"
        args.plot_x_dimension = "seconds"
        args.plot_colormap_min = None
        args.plot_colormap_max = None
        args.plot_colormap_max_percentile = None
        args.map_tile = None
        args.ros_map_yaml = None
        args.serialize_plot = None
        save_path = Path(args.traj_path / "gt_ape_align.png")
        args.save_plot = save_path
        args.no_warnings = True

        plot_result(args, ape_trans_result, traj_ref, traj_est_use)

        results.append((subject, relative_path[1], size, position, gt_length, "ape_translation (m)",
         ape_trans_result.stats["max"], ape_trans_result.stats["mean"], ape_trans_result.stats["median"], ape_trans_result.stats["min"], ape_trans_result.stats["rmse"],
         ape_trans_result.stats["sse"], ape_trans_result.stats["std"], len(failure_indices)*0.1))
    
        
        failure_detected, failure_indices = detect_estimation_failure(traj_est_use.positions_xyz, traj_ref.positions_xyz, threshold=5)
        # failure_detected = False
        if failure_detected:
            log_file_location = f"results/get_metrics/3m_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            # Set up logging
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(levelname)s - %(message)s",
                handlers=[
                    logging.FileHandler(log_file_location),  # Log to file
                    logging.StreamHandler()  # Print to console
                ]
            )
            logging.info(f"Logging started. Saving logs to {log_file_location}")
            logging.info(f'could not calculate ape translation')
            logging.info(f"{subject, relative_path[1], size, position}")
            print(len(failure_indices))
            logging.error(f"deviation greater than 3m for {len(failure_indices)*0.1}% frames")
        v_thresh = 1e-4  # Velocity threshold (e.g., 0.05 m/s)
        window_size = 100  # Number of frames in the sliding window
        fail_thresh_time = 200  # Failure threshold in seconds

        failure, save_message = check_failure(traj_est_use.positions_xyz, traj_est_use.timestamps, v_thresh, window_size, fail_thresh_time)
        # print(org_traj_est.positions_xyz - traj_est.positions_xyz)
        # Detect failure
        # print(f"Failure Detected: {failure_detected}")
        # print(f"Failure Indices: {failure_indices}")
        if failure is True:
            log_file_location = f"results/get_metrics/low_velocity_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            # Set up logging
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(levelname)s - %(message)s",
                handlers=[
                    logging.FileHandler(log_file_location),  # Log to file
                    logging.StreamHandler()  # Print to console
                ]
            )
            logging.info(f"Logging started. Saving logs to {log_file_location}")
            logging.info(f'could not calculate ape translation')
            logging.info(f"{subject, relative_path[1], size, position}")
            logging.error('estimation')
            logging.error(save_message)
            # logging.error(f"Failure Detected: {failure_detected}")
            # logging.error(f"Failure Indices: {failure_indices}")
        
        failure, save_message = check_failure(traj_ref.positions_xyz, traj_ref.timestamps, v_thresh, window_size, fail_thresh_time)
        if failure is True:
            logging.error('reference')
            logging.error(save_message)
        

        print(f'traj_est has {traj_est_use.timestamps.shape} frames ')

    except Exception as e:
        # Generate log file name with timestamp
        log_file_location = f"results/get_metrics/metrics_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_file_location),  # Log to file
                logging.StreamHandler()  # Print to console
            ]
        )
        logging.info(f"Logging started. Saving logs to {log_file_location}")
        logging.info(f'could not calculate ape translation')
        logging.info(f"{subject, relative_path[1], size, position}")
        logging.error(e)

    try:
        traj_ref_use = copy.deepcopy(traj_ref)
        rot_result = main_ape.ape(traj_ref, traj_est_use, est_name='traj', 
                                pose_relation=PoseRelation.rotation_angle_rad, align=True, correct_scale=True)
        results.append((subject, relative_path[1], size, position, gt_length, "rotation (m)",
         rot_result.stats["max"], rot_result.stats["mean"], rot_result.stats["median"], rot_result.stats["min"], rot_result.stats["rmse"],
         rot_result.stats["sse"], rot_result.stats["std"], 0))
    except Exception as e:
        # Generate log file name with timestamp
        log_file_location = f"results/get_metrics/metrics_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_file_location),  # Log to file
                logging.StreamHandler()  # Print to console
            ]
        )
        logging.info(f"Logging started. Saving logs to {log_file_location}")
        logging.info(f'could not calculate rotation')
        logging.info(f"{subject, relative_path[1], size, position}")
        logging.error(e)

    try:
        # rpe_trans_result = main_rpe.rpe(traj_ref, traj_est, est_name='traj', delta=1, delta_unit=Unit.meters,
        #                                 pose_relation=PoseRelation.point_distance,align=True, correct_scale=True,
        #                                 pairs_from_reference=True, all_pairs=True)
        traj_est_use = copy.deepcopy(traj_est)
        rpe_trans_result = main_rpe.rpe(traj_ref, traj_est_use, est_name='traj', delta=10, delta_unit=Unit.frames,
                                        pose_relation=PoseRelation.point_distance,align=True, correct_scale=True,
                                        pairs_from_reference=True, all_pairs=False)
        from evo.common_ape_rpe import plot_result
        args.plot = False
        args.plot_mode = "xyz"
        args.plot_x_dimension = "seconds"
        args.plot_colormap_min = None
        args.plot_colormap_max = None
        args.plot_colormap_max_percentile = None
        args.map_tile = None
        args.ros_map_yaml = None
        args.serialize_plot = None
        save_path = Path(args.traj_path / "gt_rpe.png")
        args.save_plot = save_path
        args.no_warnings = True

        plot_result(args, rpe_trans_result, traj_ref, traj_est_use)
        results.append((subject, relative_path[1], size, position, gt_length, "rpe_translation (m)",
         rpe_trans_result.stats["max"], rpe_trans_result.stats["mean"], rpe_trans_result.stats["median"], rpe_trans_result.stats["min"], rpe_trans_result.stats["rmse"],
         rpe_trans_result.stats["sse"], rpe_trans_result.stats["std"], 0))
    except Exception as e:
        # Generate log file name with timestamp
        log_file_location = f"results/get_metrics/metrics_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_file_location),  # Log to file
                logging.StreamHandler()  # Print to console
            ]
        )
        logging.info(f"Logging started. Saving logs to {log_file_location}")
        logging.info(f'could not calculate rpe translation')
        logging.info(f"{subject, relative_path[1], size, position}")
        logging.error(e)

    try:
        traj_ref_use = copy.deepcopy(traj_est)
        ape_point_result = main_ape.ape(traj_ref, traj_est_use, est_name='traj', 
                                    pose_relation=PoseRelation.point_distance, align=True, correct_scale=True)
        results.append((subject, relative_path[1], size, position, gt_length, "ape_point_distance(m)",
         ape_point_result.stats["max"], ape_point_result.stats["mean"], ape_point_result.stats["median"], ape_point_result.stats["min"], ape_point_result.stats["rmse"],
         ape_point_result.stats["sse"], ape_point_result.stats["std"], 0))
    except Exception as e:
        # Generate log file name with timestamp
        log_file_location = f"results/get_metrics/metrics_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_file_location),  # Log to file
                logging.StreamHandler()  # Print to console
            ]
        )
        logging.info(f"Logging started. Saving logs to {log_file_location}")
        logging.info(f'could not calculate ape point distance')
        logging.info(f"{subject, relative_path[1], size, position}")
        logging.error(e)

    args.csv_file = Path(Path(args.traj_path) / "metrics.csv")
    save_metrics(args.csv_file, results)
    

    # Example new data row(s)
    # results = [
    #     (subject, relative_path[1], size, position, "ape_translation (m)",
    #      ape_trans_result.stats["max"], ape_trans_result.stats["mean"], ape_trans_result.stats["median"], ape_trans_result.stats["min"], ape_trans_result.stats["rmse"],
    #      ape_trans_result.stats["sse"], ape_trans_result.stats["std"]),
    #     (subject, relative_path[1], size, position, "rpe_translation (m)",
    #      rpe_trans_result.stats["max"], rpe_trans_result.stats["mean"], rpe_trans_result.stats["median"], rpe_trans_result.stats["min"], rpe_trans_result.stats["rmse"],
    #      rpe_trans_result.stats["sse"], rpe_trans_result.stats["std"]),
    #     (subject, relative_path[1], size, position, "rpe_point_distance(m)",
    #      ape_point_result.stats["max"], ape_point_result.stats["mean"], ape_point_result.stats["median"], ape_point_result.stats["min"], ape_point_result.stats["rmse"],
    #      ape_point_result.stats["sse"], ape_point_result.stats["std"]),
    #      (subject, relative_path[1], size, position, "rotation (m)",
    #      rot_result.stats["max"], rot_result.stats["mean"], rot_result.stats["median"], rot_result.stats["min"], rot_result.stats["rmse"],
    #      rot_result.stats["sse"], rot_result.stats["std"])
    # ]

    # print(ape_trans_result)
    # print(rpe_trans_result)
    # print(rot_result)
    # print(ape_point_result)

    # existing_df = pd.read_csv(args.csv_file)
    # avg_errors_per_limb = existing_df.groupby(["Limb", "Metric"])[["mean", "median", "rmse"]].mean()
    # print(avg_errors_per_limb)



