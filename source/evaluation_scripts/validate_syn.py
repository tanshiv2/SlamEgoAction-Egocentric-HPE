import sys
sys.path.append('droid_slam')
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"


from tqdm import tqdm
import numpy as np
import torch
import lietorch
import cv2
import os
import glob 
import time
import argparse
import ipdb

import torch.nn.functional as F
from droid import Droid
import pandas as pd
from pathlib import Path

import evo
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface
from evo.core import sync
import evo.main_ape as main_ape
from evo.core.metrics import PoseRelation
import copy
# from utils.generate_syn_gt import generate_syn_gt

def show_image(image):
    # print(image.shape)
    image = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
    
    cv2.imshow('image', image / 255.0)
    cv2.waitKey(1)

def image_stream(datapath, socket, image_size=[320, 512], batch_size=None, index=None):
    """ image generator """

    fx, fy, cx, cy = 192.28, 192.28, 320, 180

    # K_l = np.array([fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]).reshape(3,3)
    # d_l = np.array([-2.74446244e-01, 1.12969177e-01, -9.79796499e-05, 1.82127766e-04, -2.49286124e-02])

    # import ipdb; ipdb.set_trace()
    # timestamps_loc = os.path.join(datapath, f"socket{socket}_timestamps.txt")
    # if not os.path.exists(timestamps_loc):
    #     generate_syn_gt(datapath, socket)

    # df = pd.read_csv(os.path.join(datapath, f"socket{socket}_timestamps.txt"), sep="\s+", header=None, names=["timestamp", "filename"])
    images_list = sorted(glob.glob(os.path.join(datapath, "images", '*.jpg')))
    images_list = [i for i in images_list if f"socket{socket}" in i][::2]
    # print(images_list)
    # import ipdb; ipdb.set_trace()
    # assuming all images are the same size
    sample_image = cv2.imread(images_list[0])
    h0, w0, _ = sample_image.shape

    # Compute new size only once
    scaling_factor = np.sqrt((384 * 512) / (h0 * w0))
    h1, w1 = int(h0 * scaling_factor), int(w0 * scaling_factor)
     # Precompute intrinsics tensor (remains constant for all frames)
    intrinsics = torch.as_tensor([fx, fy, cx, cy]).cuda()
    intrinsics[0::2] *= (w1 / w0)  # Adjust cx and fx
    intrinsics[1::2] *= (h1 / h0)  # Adjust cy and fy

    if batch_size and index:
        if index+batch_size < len(images_list):
            images_list = images_list[index:index+batch_size]
        else:
            images_list = images_list[index:]
        print(f"Operating at index: {index}")
    
    # import ipdb; ipdb.set_trace()
    
    for t, imfile in enumerate(images_list):
        image = cv2.imread(imfile)
        h0, w0, _ = image.shape
        # assume there is no distortion
        # image = cv2.undistort(image, K_l, d_l)
        h1 = int(h0 * np.sqrt((384 * 512) / (h0 * w0)))
        w1 = int(w0 * np.sqrt((384 * 512) / (h0 * w0)))
        image = cv2.resize(image, (w1, h1))
        image = image[:h1-h1%8, :w1-w1%8]
        image = torch.from_numpy(image).permute(2,0,1)

        yield t, image[None], intrinsics

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath")
    parser.add_argument("--ground_truth")
    parser.add_argument("--weights", default="droid.pth")
    parser.add_argument("--t0", default=0, type=int, help="starting frame")
    parser.add_argument("--buffer", type=int, default=1000)
    parser.add_argument("--image_size", default=[328, 584])
    parser.add_argument("--disable_vis", action="store_true")
    parser.add_argument("--batch_size", default=None, type=int)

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
    args = parser.parse_args()

    args.stereo = False
    args.initialized = False
    torch.multiprocessing.set_start_method('spawn')
    # import ipdb; ipdb.set_trace()

    print("Running evaluation on {}".format(args.datapath))
    if args.batch_size is not None:
        image_files = sorted(glob.glob(os.path.join(args.datapath, "*.jpg")))[::2]
        traj_est = np.empty((0,7))
        # Initialize index
        index = 0
        total_frames = len(image_files)
        while index < total_frames:
            if index == 0:
                args.initialized = False
            else:
                args.initialized = False
            droid = Droid(args)
            # import ipdb; ipdb.set_trace()
            for (t, image, intrinsics) in tqdm(image_stream(datapath=args.datapath, batch_size=int(args.batch_size), index=index)):
                if t < args.t0:
                    continue
                # if not args.disable_vis:
                    # show_image(image)
                droid.track(t, image, intrinsics=intrinsics)

            traj_est = np.vstack((traj_est, droid.terminate(image_stream(datapath=args.datapath, batch_size=int(args.batch_size), index=index))))
            # import ipdb; ipdb.set_trace()
            del droid
            torch.cuda.empty_cache()
            print('shape of trajectory estimation', traj_est.shape)
            index += args.batch_size*2  # Move to next batch
    else:   
        tstamps = []
        for socket in range(1,7):
            droid = Droid(args)
            time.sleep(5)
            print(f'processing socket {socket}')
            for (t, image, intrinsics) in tqdm(image_stream(args.datapath, socket)):
                if t < args.t0:
                    continue
                # pass
                # show_image(image)
                # ipdb.set_trace()
                droid.track(t, image, intrinsics=intrinsics)
            traj_est = droid.terminate(image_stream(args.datapath, socket))
            del droid
            ### run evaluation ###

            print("#"*20 + " Results...")

            # read all png images in folder
            # images_list = sorted(glob.glob(os.path.join(args.datapath, '*.jpg')))
            # df = pd.read_csv(os.path.join(args.datapath, f"socket{socket}_timestamps.txt"), sep="\s+", header=None, names=["timestamp", "filename"])
            # df = pd.read_csv(os.path.join(args.datapath, f"socket{socket}_gt.txt"), sep="\s+", header=None, names=["timestamp", "filename"])

            # tstamps = df["timestamp"]
            
            # create paths
            base_dir = os.path.basename(os.path.normpath(args.datapath))
            position = base_dir.split("_")[0]
            # Convert the input path to a Path object
            input_path = Path(args.datapath)

            # Extract the parts you want (e.g., 'subject001/s1/Head_2k/')
            relative_path = input_path.parts[-3:]  # ['HumanEva__', 'S1', 'sequence', '']
            # data_type = input_path.parts[-5]
            output_base = "source/reconstructions/"
            # output_base_dir = Path(output_base, data_type)
            # traj_path = Path(output_base_dir, *relative_path[0:2], relative_path[3])

            # Make sure the output directory and all necessary parent directories exist
            
            position = base_dir.split("_")[0]
            traj_path = Path("source/reconstructions/HumanEva", relative_path[0], relative_path[1], relative_path[2], f"socket{socket}")
            traj_path.mkdir(parents=True, exist_ok=True)


            if not os.path.exists(traj_path):
                os.makedirs(traj_path, exist_ok=True)

            # gt_file = os.path.join(args.datapath, 'groundtruth.txt')
            gt_file = os.path.join(args.datapath, f"socket{socket}_gt.txt")
            # read timestamps, rotations (quaternion), translation from groundtruth
            traj_ref = file_interface.read_tum_trajectory_file(gt_file)  

            traj_est = PoseTrajectory3D(
                positions_xyz=traj_est[args.t0:,:3],
                orientations_quat_wxyz=traj_est[args.t0:,3:],
                timestamps=traj_ref.timestamps[args.t0::2])
            # check for matching timestamps between both trajectories
            # traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)

            # traj_ref.positions_xyz = traj_ref.positions_xyz[x:]
            # traj_ref.orientations_quat_wxyz = traj_ref.orientations_quat_wxyz[x:]
            # traj_ref.timestamps = traj_ref.timestamps[x:]

            # import ipdb; ipdb.set_trace()
            # traj_est_aligned = copy.deepcopy(traj_est)
            # traj_est_aligned.align(traj_ref, correct_scale=True)
            np.savez(os.path.join(traj_path, f"pred.npz"), 
                positions_xyz=traj_est.positions_xyz, 
                orientations_quat_wxyz=traj_est.orientations_quat_wxyz, 
                timestamps=traj_est.timestamps)
            
            # result = main_ape.ape(traj_ref, traj_est, est_name='traj', 
            #     pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)

            # print(result)


