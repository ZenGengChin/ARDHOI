import torch

import numpy as np

from typing import Union, Literal
from src.utils.motion_utils.motionunify import recover_from_ric, recover_from_rot
from src.utils.motion_utils.rotation_conversions import rotation_6d_to_matrix
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from src.utils.motion_utils.param_utils import (t2m_full_chain,
                                                t2m_kinematic_chain)
from torch import Tensor
import torch
from tqdm import tqdm
import open3d as o3d
from open3d import visualization

def plot_omomo263hoi(omomo263hoi:np.ndarray, 
                     object_data:np.ndarray=None,
                     point_cloud:np.ndarray=None,
                     output_file:str = './a.mp4', 
                     size:int=0.5,
                     interval:int=30,
                     style:str='left'):
    
    """ 
    * animation_data: ndarray [T, 22 + , 3]
    * object_data: ndarray [T, 3 + 9] or None
    """
    if type(omomo263hoi) is not Tensor:
        omomo263hoi = torch.tensor(omomo263hoi)
    animation_data = recover_from_ric(omomo263hoi[:,:263]).numpy()
    
    
    L, J, _ = animation_data.shape

    # Extract X, Y, and Z coordinates for each animation frame
    # animation_data = get_transform_matrix(style=style) *
    X = animation_data[:, :, 0]
    Y = animation_data[:, :, 1]
    Z = animation_data[:, :, 2]

    MINS = animation_data.min(axis=0).min(axis=0)
    MAXS = animation_data.max(axis=0).max(axis=0)
    
    point_cloud_frames = []
    
    if object_data is not None and point_cloud is not None:
        ''' Do point cloud plot [256, 3]'''
        for f in tqdm(range(L)):
            otrans = object_data[f,:3]
            orot = object_data[f,3:12].reshape(3,3)
            com = np.mean(point_cloud, axis=0)
            p = point_cloud - com
            # print(type(p), type(com), type(orot))
            p = point_cloud @ orot.T
            p = p + otrans
            point_cloud_frames.append(p)
        point_cloud_frames = np.stack(point_cloud_frames)

    def update_plot(frame):
        ax.clear()
        ax.scatter(X[frame], Y[frame], Z[frame], c='b', marker='o', s=size)
        ax.set_xlabel('X-axis')
        ax.set_ylabel('Y-axis')
        ax.set_zlabel('Z-axis')
        ax.set_title(f'Frame: {frame}')
        # ax.set_xlim((-1,1))
        # ax.set_ylim((-0.1,2))
        # ax.set_zlim3d((-1,1))
            
        radius = 3
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([-radius / 3., radius * 2 / 3.])
        
        
        plot_xzPlane(MINS[0], MAXS[0] , 0, MINS[2],
                     MAXS[2] )

        if object_data is not None and point_cloud is None:
            otrans = object_data[:,:3]
            ax.scatter(otrans[frame, 0],otrans[frame, 1],otrans[frame, 2], c='r', marker='o', s=2 * size)
        
        elif object_data is not None and point_cloud is not None:
            for i in range(len(point_cloud_frames[0])):
                ax.scatter(point_cloud_frames[frame,i, 0],
                           point_cloud_frames[frame,i, 1],
                           point_cloud_frames[frame,i, 2], c='r', marker='o', s=size)
            
        
        for branch in t2m_kinematic_chain:
            for j in range(1,len(branch)):
                ax.plot([X[frame, branch[j]], X[frame, branch[j-1]]], 
                        [Y[frame, branch[j]], Y[frame, branch[j-1]]],
                        [Z[frame, branch[j]], Z[frame, branch[j-1]]],
                        color = 'b', linewidth=2)
        
     
        
        plt.axis('on')
        #ax.set_xticklabels([])
        #ax.set_yticklabels([])
        #ax.set_zticklabels([])
       
    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)
       


    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    num_frames = L
    ani = FuncAnimation(fig, update_plot, frames=num_frames, interval=interval)

    # Save the animation as a video file
    plt.show()
    ani.save(output_file, writer='imagemagick')
    
    plt.close()
    

import time
    
def plot_point_cloud(point_cloud: np.ndarray,
                     translation: np.ndarray,
                     rotation: np.ndarray,
                     loop: bool = True,
                     camera_position: np.ndarray = np.array([0, 8, 16]),
                     camera_lookat: np.ndarray = np.array([0, 0, 0]),
                     camera_up: np.ndarray = np.array([0, 1, 0]),
                     fov:np.ndarray=np.array([])):
    # print(point_cloud.shape, translation.shape, rotation.shape)
    rotated_point = np.einsum('ijk,mk->imj', rotation, point_cloud)
    transformed_point = rotated_point + translation.reshape(-1, 1, 3)
    
    
    coor_frame = o3d.geometry.TriangleMesh.create_coordinate_frame()
    
    
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    
    # vis.add_geometry(coor_frame)
    

    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(transformed_point[0])
    vis.add_geometry(pcd)
    

    # Set up camera parameters
    view_control = vis.get_view_control()
    view_control.set_lookat(camera_lookat)
    view_control.set_front(camera_position)
    view_control.set_up(camera_up)
    view_control.set_zoom(1.5)
    # view_control.change_field_of_view(1.0)    

    frame = 0
    num_frames = len(translation)
    interval = 1.0 / 30.0

    while True:
        pcd.points = o3d.utility.Vector3dVector(transformed_point[frame])
        vis.update_geometry(pcd)
        vis.poll_events()
        vis.update_renderer()
        frame = (frame + 1) % num_frames if loop else frame + 1
        if not loop and frame >= num_frames:
            break
        
        time.sleep(interval)

    vis.destroy_window()



import numpy as np
import open3d as o3d
import time

def plot_omomo263hoi_open3d(point_cloud: np.ndarray,
                                 translation: np.ndarray,
                                 rotation: np.ndarray,
                                 joint_positions: np.ndarray,      # Shape [num_frames, num_joints, 3]
                                 loop: bool = True,
                                 camera_position: np.ndarray = np.array([0, 8, 16]),
                                 camera_lookat: np.ndarray = np.array([0, 0, 0]),
                                 camera_up: np.ndarray = np.array([0, 1, 0]),
                                 fov: np.ndarray = np.array([])):
    """
    Visualize the point cloud and human joints with bone connections using Open3D.

    Args:
        point_cloud (np.ndarray): The point cloud data. Shape [num_frames, num_points, 3].
        translation (np.ndarray): Translation data for each frame. Shape [num_frames, 3].
        rotation (np.ndarray): Rotation matrices for each frame. Shape [num_frames, 3, 3].
        joint_positions (np.ndarray): Joint positions for each frame. Shape [num_frames, num_joints, 3].
        t2m_kinematic_chain (list): Kinematic chain, list of lists of joint indices.
        loop (bool): Whether to loop the animation.
        camera_position (np.ndarray): Camera position.
        camera_lookat (np.ndarray): Camera lookat point.
        camera_up (np.ndarray): Camera up vector.
        fov (np.ndarray): Field of view (optional).
    """
    # Rotate and translate the point cloud
    # point_cloud -= np.mean(point_cloud, axis=0)
    rotated_point = np.einsum('ijk,mk->imj', rotation, point_cloud)
    transformed_point = rotated_point + translation.reshape(-1, 1, 3)
    
    # Create Open3D visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    
    # Add coordinate frame
    coor_frame = o3d.geometry.TriangleMesh.create_coordinate_frame()
    vis.add_geometry(coor_frame)
    
    # Add point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(transformed_point[0])
    vis.add_geometry(pcd)
    
    # Create and add joint points (increased size for visibility)
    def create_joint_points(positions, radius=0.05):
        """
        Create a point cloud for the joints with increased size.
        """
        joint_pcd = o3d.geometry.PointCloud()
        joint_pcd.points = o3d.utility.Vector3dVector(positions)
        joint_pcd.paint_uniform_color([0, 0, 0])  # Red color for joints
        return joint_pcd

    joint_pcd = create_joint_points(joint_positions[0])
    vis.add_geometry(joint_pcd)
    
    # Create and add joint connections (skeleton)
    def create_line_set_from_connections(positions, connections):
        lines = []
        for branch in connections:
            for j in range(1, len(branch)):
                lines.append([branch[j-1], branch[j]])
        line_set = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(positions),
            lines=o3d.utility.Vector2iVector(lines)
        )
        line_set.colors = o3d.utility.Vector3dVector(np.ones((len(lines), 3)) * [0, 0, 0])  # Green color for connections
        return line_set

    line_set = create_line_set_from_connections(joint_positions[0], t2m_kinematic_chain)
    vis.add_geometry(line_set)
    
    # Set up camera parameters
    view_control = vis.get_view_control()
    view_control.set_lookat(camera_lookat)
    view_control.set_front(camera_position)
    view_control.set_up(camera_up)
    view_control.set_zoom(1.5)
    
    def set_point_size(pcd, size):
        """
        Set the point size for a point cloud in Open3D.
        """
        renderer = vis.get_render_option()
        renderer.point_size = size
        renderer.line_width = 10
    
    set_point_size(joint_pcd, size=10)
    

    
    frame = 0
    num_frames = len(translation)
    interval = 1.0 / 30.0

    while True:
        # Update point cloud
        pcd.points = o3d.utility.Vector3dVector(transformed_point[frame])
        
        # Update joint points
        joint_pcd.points = o3d.utility.Vector3dVector(joint_positions[frame])
        
        # Update joint connections
        line_set.points = o3d.utility.Vector3dVector(joint_positions[frame])
        
        # Update visualizer
        
        vis.update_geometry(pcd)
        vis.update_geometry(joint_pcd)
        vis.update_geometry(line_set)
        vis.poll_events()
        vis.update_renderer()
        
        frame = (frame + 1) % num_frames if loop else frame + 1
        if not loop and frame >= num_frames:
            break
        
        time.sleep(interval)

    vis.destroy_window()


