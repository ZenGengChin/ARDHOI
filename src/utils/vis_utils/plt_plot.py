import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from src.utils.motion_utils.param_utils import (t2m_full_chain,
                                                t2m_kinematic_chain)


def get_transform_matrix(style:str='left'):
    """ Generate an np matrix for transformer matrix, the default 
        is the visulization system using z-height (x, y, z) in
        matplotlib and blender.
    Args:
        style (str, optional): _description_. Defaults to 'left'.
    """
    if style == 'left':
        matrix = np.array([[1, 0, 0],[0, 1, 0],[0, 0, 1]])
    
    elif style == 'right':
        matrix = np.array([[1, 0, 0],[0, 0, 1],[0, 1, 0]])
        
    return matrix
    
    


def plot_point_scatter_animation(animation_data:np.ndarray, 
                                 object_data:np.ndarray=None,
                                 output_file:str = './a.mp4', 
                                 size:int=2,
                                 interval:int=30,
                                 style:str='left'):
    
    """ 
    * animation_data: ndarray [T, 22 + , 3]
    * object_data: ndarray [T, 3 + 9 + 9] or None
    """
    
    L, J, _ = animation_data.shape

    # Extract X, Y, and Z coordinates for each animation frame
    # animation_data = get_transform_matrix(style=style) *
    X = animation_data[:, :, 0]
    Y = animation_data[:, :, 1]
    Z = animation_data[:, :, 2]

    MINS = animation_data.min(axis=0).min(axis=0)
    MAXS = animation_data.max(axis=0).max(axis=0)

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

        if object_data is not None:
            otrans = object_data[:,:3]
            ax.scatter(otrans[frame, 0],otrans[frame, 1],otrans[frame, 2], c='r', marker='o', s=2 * size)
        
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