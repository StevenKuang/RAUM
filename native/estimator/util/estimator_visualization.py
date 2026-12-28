import torch
import cv2
import lietorch
import raum_backends
import time
import argparse
import numpy as np
import open3d as o3d

from lietorch import SE3
import geom.projective_ops as pops

CAM_POINTS = np.array([
        [ 0,   0,   0],
        [-1,  -1, 1.5],
        [ 1,  -1, 1.5],
        [ 1,   1, 1.5],
        [-1,   1, 1.5],
        [-0.5, 1, 1.5],
        [ 0.5, 1, 1.5],
        [ 0, 1.2, 1.5]])

CAM_LINES = np.array([
    [1,2], [2,3], [3,4], [4,1], [1,0], [0,2], [3,0], [0,4], [5,7], [7,6]])

def white_balance(img):
    # from https://stackoverflow.com/questions/46390779/automatic-white-balancing-with-grayworld-assumption
    result = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    avg_a = np.average(result[:, :, 1])
    avg_b = np.average(result[:, :, 2])
    result[:, :, 1] = result[:, :, 1] - ((avg_a - 128) * (result[:, :, 0] / 255.0) * 1.1)
    result[:, :, 2] = result[:, :, 2] - ((avg_b - 128) * (result[:, :, 0] / 255.0) * 1.1)
    result = cv2.cvtColor(result, cv2.COLOR_LAB2BGR)
    return result

def create_camera_actor(g, scale=0.05):
    """ build open3d camera polydata """
    camera_actor = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(scale * CAM_POINTS),
        lines=o3d.utility.Vector2iVector(CAM_LINES))

    color = (g * 1.0, 0.5 * (1-g), 0.9 * (1-g))
    camera_actor.paint_uniform_color(color)
    return camera_actor

def create_point_actor(points, colors):
    """ open3d point cloud from numpy array """
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    point_cloud.colors = o3d.utility.Vector3dVector(colors)
    return point_cloud

def estimator_visualization(video, device="cuda:0"):
    """ DROID visualization frontend """

    torch.cuda.set_device(device)
    estimator_visualization.video = video
    estimator_visualization.cameras = {}
    estimator_visualization.points = {}
    estimator_visualization.warmup = 8
    estimator_visualization.scale = 1.0
    estimator_visualization.cam_scale = 1.0
    estimator_visualization.cam_line_width = 1.0
    estimator_visualization.ix = 0
    estimator_visualization.filter_thresh = 0.005
    estimator_visualization.follow_cam = True
    estimator_visualization.latest_c2w = None

    def toggle_follow_cam(vis):
        estimator_visualization.follow_cam = not estimator_visualization.follow_cam
        # print(f"[droidvis] Follow cam: {estimator_visualization.follow_cam}")

    def increase_cam_line_width(vis):
        estimator_visualization.cam_line_width = min(estimator_visualization.cam_line_width + 1.0, 20.0)
        vis.get_render_option().line_width = estimator_visualization.cam_line_width
        # print(f"[droidvis] Camera line width: {estimator_visualization.cam_line_width:.1f}")

    def decrease_cam_line_width(vis):
        estimator_visualization.cam_line_width = max(estimator_visualization.cam_line_width - 1.0, 1.0)
        vis.get_render_option().line_width = estimator_visualization.cam_line_width
        # print(f"[droidvis] Camera line width: {estimator_visualization.cam_line_width:.1f}")

    def increase_cam_scale(vis):
        estimator_visualization.cam_scale *= 1.5
        # print(f"[droidvis] Camera scale: {estimator_visualization.cam_scale:.3f}")
        with estimator_visualization.video.get_lock():
            estimator_visualization.video.dirty[:estimator_visualization.video.counter.value] = True

    def decrease_cam_scale(vis):
        estimator_visualization.cam_scale /= 1.5
        # print(f"[droidvis] Camera scale: {estimator_visualization.cam_scale:.3f}")
        with estimator_visualization.video.get_lock():
            estimator_visualization.video.dirty[:estimator_visualization.video.counter.value] = True

    def increase_filter(vis):
        estimator_visualization.filter_thresh *= 2
        with estimator_visualization.video.get_lock():
            estimator_visualization.video.dirty[:estimator_visualization.video.counter.value] = True

    def decrease_filter(vis):
        estimator_visualization.filter_thresh *= 0.5
        with estimator_visualization.video.get_lock():
            estimator_visualization.video.dirty[:estimator_visualization.video.counter.value] = True

    def animation_callback(vis):
        cam = vis.get_view_control().convert_to_pinhole_camera_parameters()

        with torch.no_grad():

            with video.get_lock():
                t = video.counter.value 
                dirty_index, = torch.where(video.dirty.clone())
                dirty_index = dirty_index

            if len(dirty_index) == 0:
                return

            video.dirty[dirty_index] = False

            # convert poses to 4x4 matrix
            poses = torch.index_select(video.poses, 0, dirty_index)
            Ps = SE3(poses).inv().matrix().cpu().numpy()

            disps = torch.index_select(video.disps, 0, dirty_index)
            images = torch.index_select(video.images, 0, dirty_index.cpu())
            images = images.cpu()[...,3::8,3::8].permute(0,2,3,1) / 255.0
            points = raum_backends.iproj(SE3(poses).inv().data, disps, video.intrinsics[0]).cpu()

            thresh = estimator_visualization.filter_thresh * torch.ones_like(disps.mean(dim=[1,2]))
            count = raum_backends.depth_filter(
                video.poses, video.disps, video.intrinsics[0], dirty_index, thresh)

            count = count.cpu()
            disps = disps.cpu()
            # masks = ((count >= 2) & (disps > .5*disps.mean(dim=[1,2], keepdim=True)))
            masks = ((count >= 2) & (disps > .1*disps.mean(dim=[1,2], keepdim=True)))
            
            for i in range(len(dirty_index)):
                pose = Ps[i]
                ix = dirty_index[i].item()

                if ix in estimator_visualization.cameras:
                    vis.remove_geometry(estimator_visualization.cameras[ix])
                    del estimator_visualization.cameras[ix]

                if ix in estimator_visualization.points:
                    vis.remove_geometry(estimator_visualization.points[ix])
                    del estimator_visualization.points[ix]

                ### add camera actor ###
                s = estimator_visualization.cam_scale
                if i == (len(dirty_index) -1):
                    cam_actor = create_camera_actor(True, scale=0.1*0.5*s)
                else:
                    cam_actor = create_camera_actor(False, scale=0.05*0.5*s)
                cam_actor.transform(pose)
                vis.add_geometry(cam_actor)
                estimator_visualization.cameras[ix] = cam_actor

                mask = masks[i].reshape(-1)
                pts = points[i].reshape(-1, 3)[mask].cpu().numpy()
                clr = images[i].reshape(-1, 3)[mask].cpu().numpy()
                
                ## add point actor ###
                point_actor = create_point_actor(pts, clr)
                vis.add_geometry(point_actor)
                estimator_visualization.points[ix] = point_actor

            # store latest camera-to-world for follow-cam
            if len(Ps) > 0:
                estimator_visualization.latest_c2w = Ps[-1]

            # hack to allow interacting with vizualization during inference
            if estimator_visualization.follow_cam and estimator_visualization.latest_c2w is not None:
                latest_c2w = estimator_visualization.latest_c2w
                # place viewer 0.5 units behind camera along its local -Z axis
                viewer_c2w = latest_c2w.copy()
                viewer_c2w[:3, 3] = latest_c2w[:3, 3] - 0.5 * latest_c2w[:3, 2]
                viewer_w2c = np.linalg.inv(viewer_c2w)
                cam_params = vis.get_view_control().convert_to_pinhole_camera_parameters()
                cam_params.extrinsic = viewer_w2c
                vis.get_view_control().convert_from_pinhole_camera_parameters(cam_params, allow_arbitrary=True)
            elif len(estimator_visualization.cameras) >= estimator_visualization.warmup:
                cam = vis.get_view_control().convert_from_pinhole_camera_parameters(cam, allow_arbitrary=True)

            estimator_visualization.ix += 1
            vis.poll_events()
            vis.update_renderer()

    ### create Open3D visualization ###
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.register_animation_callback(animation_callback)
    vis.register_key_callback(ord("S"), increase_filter)
    vis.register_key_callback(ord("A"), decrease_filter)
    vis.register_key_callback(ord("F"), toggle_follow_cam)
    vis.register_key_callback(ord("E"), increase_cam_scale)
    vis.register_key_callback(ord("D"), decrease_cam_scale)
    vis.register_key_callback(ord("W"), increase_cam_line_width)
    vis.register_key_callback(ord("Q"), decrease_cam_line_width)
    # 
    # vis.create_window(height=480*2-200, width=2560-1280-40, left=1280+40, top=0)
    vis.create_window(height=int((480*2-200)//2*1.3), width=1920-960, left=960, top=0)
    vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(0.1))

    vis.run()
    vis.destroy_window()
