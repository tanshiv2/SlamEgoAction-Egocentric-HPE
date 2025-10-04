import torch
import lietorch
import numpy as np

from droid_net import DroidNet
from depth_video import DepthVideo
from motion_filter import MotionFilter
from droid_frontend import DroidFrontend
from droid_backend import DroidBackend
from trajectory_filler import PoseTrajectoryFiller

from collections import OrderedDict
from torch.multiprocessing import Process
import gc


class Droid:
    def __init__(self, args):
        super(Droid, self).__init__()
        self.load_weights(args.weights)
        self.args = args
        self.disable_vis = args.disable_vis

        # store images, depth, poses, intrinsics (shared between processes)
        self.video = DepthVideo(args.image_size,  args.buffer, stereo=args.stereo)

        # filter incoming frames so that there is enough motion
        self.filterx = MotionFilter(self.net, self.video, thresh=args.filter_thresh)

        # frontend process
        self.frontend = DroidFrontend(self.net, self.video, self.args)
        
        # backend process
        self.backend = DroidBackend(self.net, self.video, self.args)

        # visualizer
        if not self.disable_vis:
            from visualization import droid_visualization
            # from vis_headless import droid_visualization
            # self.visualizer = Process(target=droid_visualization, args=(self.video,"saveplypath"))
            self.visualizer = Process(target=droid_visualization, args=(self.video,))

            self.visualizer.start()

        # post processor - fill in poses for non-keyframes
        self.traj_filler = PoseTrajectoryFiller(self.net, self.video)


    def load_weights(self, weights):
        """ load trained model weights """

        print(weights)
        self.net = DroidNet()
        state_dict = OrderedDict([
            (k.replace("module.", ""), v) for (k, v) in torch.load(weights).items()])

        state_dict["update.weight.2.weight"] = state_dict["update.weight.2.weight"][:2]
        state_dict["update.weight.2.bias"] = state_dict["update.weight.2.bias"][:2]
        state_dict["update.delta.2.weight"] = state_dict["update.delta.2.weight"][:2]
        state_dict["update.delta.2.bias"] = state_dict["update.delta.2.bias"][:2]

        self.net.load_state_dict(state_dict)
        # self.net.to("cpu").eval()
        self.net.to("cuda:0").eval()

    def track(self, tstamp, image, depth=None, intrinsics=None):
        """ main thread - update map """

        with torch.no_grad():
            # check there is enough motion
            self.filterx.track(tstamp, image, depth, intrinsics)

            # local bundle adjustment
            self.frontend()

            # global bundle adjustment
            # print(tstamp)
            # if (tstamp+1) % 50 == 0:
            #     print('im here')
            #     self.backend(steps=4)

    def terminate(self, stream=None):
        """ terminate the visualization process, return poses [t, q] """

        del self.frontend

        torch.cuda.empty_cache()
        print("#" * 32)

        # self.backend(7)

        torch.cuda.empty_cache()
        print("#" * 32)
        self.backend(12)

        camera_trajectory = self.traj_filler(stream)
        return camera_trajectory.inv().data.cpu().numpy()
    

    def cleanup(self):
        print("Cleaning up Droid instance...")

        # Stop visualizer process if running
        if hasattr(self, 'visualizer'):
            if self.visualizer.is_alive():
                self.visualizer.terminate()
                self.visualizer.join()
            del self.visualizer

        # Cleanup frontend and backend references
        if hasattr(self, 'frontend'):
            del self.frontend

        if hasattr(self, 'backend'):
            del self.backend

        # Cleanup trajectory filler
        if hasattr(self, 'traj_filler'):
            del self.traj_filler

        # Cleanup video and motion filter
        if hasattr(self, 'video'):
            del self.video

        if hasattr(self, 'filterx'):
            del self.filterx

        # Cleanup network and free GPU memory
        if hasattr(self, 'net'):
            del self.net

        if hasattr(self, 'args'):
            del self.args

        torch.cuda.empty_cache()
        gc.collect()

