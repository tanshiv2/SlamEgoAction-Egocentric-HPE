import torch
import cv2
import lietorch
import droid_backends
import time
import argparse
import numpy as np
import open3d as o3d
import os

from lietorch import SE3
import geom.projective_ops as pops

def create_camera_actor(g, scale=0.05):
    """ Build Open3D camera polydata """
    camera_actor = o3d.geometry.LineSet()
    camera_actor.points = o3d.utility.Vector3dVector(scale * np.array([
        [0, 0, 0], [-1, -1, 1.5], [1, -1, 1.5], [1, 1, 1.5], [-1, 1, 1.5],
        [-0.5, 1, 1.5], [0.5, 1, 1.5], [0, 1.2, 1.5]
    ]))
    camera_actor.lines = o3d.utility.Vector2iVector([
        [1, 2], [2, 3], [3, 4], [4, 1], [1, 0], [0, 2], [3, 0], [0, 4], [5, 7], [7, 6]
    ])
    color = (g * 1.0, 0.5 * (1 - g), 0.9 * (1 - g))
    camera_actor.paint_uniform_color(color)
    return camera_actor

def create_point_actor(points, colors):
    """ Create Open3D point cloud """
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    point_cloud.colors = o3d.utility.Vector3dVector(colors)
    return point_cloud

def droid_visualization(video, save_path, device="cuda:0"):
    """ DROID visualization frontend (headless mode) """

    os.makedirs(save_path, exist_ok=True)  # Ensure save directory exists

    torch.cuda.set_device(0)
    droid_visualization.video = video
    droid_visualization.cameras = {}
    droid_visualization.points = {}
    droid_visualization.ix = 0
    droid_visualization.filter_thresh = 0.3

    def animation_callback(_):
        """ Callback function to update visualization """
        with torch.no_grad():
            with video.get_lock():
                dirty_index, = torch.where(video.dirty.clone())

            if len(dirty_index) == 0:
                return

            video.dirty[dirty_index] = False
            poses = torch.index_select(video.poses, 0, dirty_index)
            disps = torch.index_select(video.disps, 0, dirty_index)
            Ps = SE3(poses).inv().matrix().cpu().numpy()

            images = torch.index_select(video.images, 0, dirty_index)
            images = images.cpu()[:, [2, 1, 0], 3::8, 3::8].permute(0, 2, 3, 1) / 255.0
            points = droid_backends.iproj(SE3(poses).inv().data, disps, video.intrinsics[0]).cpu()

            count = droid_backends.depth_filter(
                video.poses, video.disps, video.intrinsics[0], dirty_index,
                droid_visualization.filter_thresh * torch.ones_like(disps.mean(dim=[1,2]))
            ).cpu()

            masks = ((count >= 2) & (disps > 0.5 * disps.mean(dim=[1,2], keepdim=True)))

            for i in range(len(dirty_index)):
                pose = Ps[i]
                ix = dirty_index[i].item()

                mask = masks[i].reshape(-1)
                pts = points[i].reshape(-1, 3)[mask].cpu().numpy()
                clr = images[i].reshape(-1, 3)[mask].cpu().numpy()

                droid_visualization.points[ix] = create_point_actor(pts, clr)

        # Save point cloud as PLY
        all_points = o3d.geometry.PointCloud()
        for point_actor in droid_visualization.points.values():
            all_points += point_actor

        o3d.io.write_point_cloud(os.path.join(save_path, "points.ply"), all_points, write_ascii=False)
        print(f"Saved point cloud to {save_path}/points.ply")

    ### **Headless Rendering (No GUI)**
    vis = o3d.visualization.rendering.OffscreenRenderer(960, 540)
    vis.scene.add_geometry("point_cloud", o3d.geometry.PointCloud(), None)

    # Run callback once (no GUI loop)
    animation_callback(None)

    print("Finished headless rendering. Exiting.")

