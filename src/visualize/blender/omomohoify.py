'''
This Amassify module is used to turn all posible motion and pose into amassify
style of Rotrigue style. This will be carried out for blender addon. 
'''

import torch
import numpy as np
from torch import Tensor
from src.utils.motion_utils.param_utils import *
from src.utils.motion_utils.rotation_conversions import axis_angle_to_quaternion

class OMOMOHoifier(object):
    ''' Amassify contains two method:
        - posify: to change the pose into amass pkl style
        - animate: to change the motion sequence in different 
            styles to amass npz style
    '''
    
    def __init__(self) -> None:
        
        self.relax_hand_pose = Tensor(relax_hand_pose).unsqueeze(0) # [90]
    
    
    def amassify(self, 
               pose_data: Tensor,
               gender: str='female',
               betas: Tensor=None,
               source_framerate: int=30,
               target_framerate: int=30,
               format:str= 'amass', 
               style:str = 'smplx',
               dataset:str = 'behave'):
        """ Change the pose data into amass npz style
        Args:
            amass_data (Tensor): pose_data should be in one of the form
                1. amass style: (trans + axis_angle)
                2. quaternion style: (trans + quaternion_rotation)
                3. joints style: (B, (L), J, 3)
                * The axis_angle could be shape
            format (str): from [amass, quaternion, joint], amass by default
            dataset (str): from ['amass', 'behave']
            style (str): 
        Return:
            pose_dict: a dict of blender of numpy
        """
        # Data unified. 
        assert format in ['amass', 'quaternion', 'joints']
        assert dataset in ['amass', 'behave', 'test']
        
        if format == 'amass':
            B = pose_data.shape[0]
            pose_data = pose_data.reshape(B, -1)
            J = pose_data.shape[1] // 3 - 1
            trans = pose_data[:, :3]
            poses = pose_data[:, 3:69]
        
        elif format == 'quaternion':
            raise NotImplementedError
        
        elif format == 'joit':
            raise NotImplementedError
        
        else:
            raise NotImplementedError
        
        if betas is None:
            betas = torch.zeros((16,))
        
        
        assert source_framerate >= target_framerate
        frame_scale = int(source_framerate // target_framerate)
        
        
        trans = trans[::frame_scale,:]
        poses = poses[::frame_scale,:]
        B = poses.shape[0]
        
        if style == 'smplx':
            result_poses, joint_names = torch.zeros(B, len(SMPLX_JOINT_NAMES) * 3), SMPLX_JOINT_NAMES
        elif style == 'smplh':
            result_poses, joint_names = torch.zeros(B, len(SMPLH_JOINT_NAMES) * 3), SMPLH_JOINT_NAMES
        elif style == 'smpl':
            result_poses, joint_names = torch.zeros(B, len(SMPL_22_JOINT_NAMES) * 3), SMPL_22_JOINT_NAMES
        else:
            raise NotImplementedError
        
        assert (J in [22, 24, 52, 55]) and (J <= result_poses.shape[1] // 3)
        
        poses_hand = self.relax_hand_pose.expand((B, -1))
        poses_jaw_eye = torch.zeros(B, 3 * 3)
        
        index_left_hand = joint_names.index('left_index1')
        index_right_hand = joint_names.index('right_index1')
        
        if J == 22:
            result_poses[:,:J * 3] = poses
            result_poses[:,J*3:(J+3)*3] = poses_jaw_eye
            result_poses[:, -poses_hand.shape[1]:] = poses_hand
        elif J == 24:
            result_poses[:, -poses_hand.shape[1]:] = poses_hand
            result_poses[:, index_left_hand] = poses[:, -2]
            result_poses[:, index_right_hand] = poses[:, -1]
            result_poses[:, 22 * 3] = poses[:, 22 * 3]
            result_poses[:,22*3:(22+3)*3] = poses_jaw_eye
        elif J == 52:
            result_poses[:,:22 * 3] = poses[:, :22*3]
            result_poses[:,22*3: 22*3+9] = poses_jaw_eye
            result_poses[:, -poses_hand.shape[1]:] = poses[:, -poses_hand.shape[1]:]
        elif J == 55:
            result_poses = poses
            
        else:
            raise NotImplementedError
            
        result_dict = {'poses':result_poses, 
                       'trans': trans, 
                       'gender': gender, 
                       'betas': betas, 
                       'mocap_framerate': target_framerate,
                       'dataset': dataset}
        
        return result_dict
    
    def amassify_dump(self, 
                      pose_data: Tensor,
                      path: str,
                      gender: str='neutral',
                      betas: Tensor=None,
                      source_framerate: int=120,
                      target_framerate: int=30,
                      format:str= 'amass', 
                      style:str = 'smplx',
                      dataset:str = 'behave'):
        """ Dumpy the pose data into amass npz style
        Args:
            pose_data (Tensor): pose_data should be in one of the form
                1. amass style: (trans + axis_angle)
                2. quaternion style: (trans + quaternion_rotation)
                3. joints style: (B, (L), J, 3)
                * The axis_angle could be shape
            path (str): output path string.
            gender (str) male, female, neutral
            betas (Tensor): (10 / 16)
            format (str): from [amass, quaternion, joint], amass by default
            dataset (str): from ['amass', 'behave']
            style (str): 
        """
        if type(pose_data) is not torch.Tensor:
            pose_data = torch.tensor(pose_data)
            
        pose_dict = self.amassify(
            pose_data=pose_data, 
            style=style,
            gender=gender,
            betas=betas,
            source_framerate=source_framerate,
            target_framerate=target_framerate,
            format=format,
            dataset=dataset)
        
        np.savez(path, **pose_dict)
        
    def hoi_dump(self, 
                pose_data: Tensor,
                path: str,
                gender: str='neutral',
                betas: Tensor=None,
                source_framerate: int=30,
                target_framerate: int=30,
                format:str= 'amass', 
                style:str = 'smplx',
                dataset:str = 'behave',
                obj_name:str='smallbox'):
        if type(pose_data) is not torch.Tensor:
            pose_data = torch.tensor(pose_data)
            
        pose_dict = self.amassify(
            pose_data=pose_data[:,:69],
            style=style,
            gender=gender,
            betas=betas,
            source_framerate=source_framerate,
            target_framerate=target_framerate,
            format=format,
            dataset=dataset)
        
        otrans = pose_data[:,69: 69 + 3]
        orot = pose_data[:,72:75]
        oscale = pose_data[:,-1:]
        
        orot = axis_angle_to_quaternion(torch.tensor(orot) if type(orot) is not Tensor else orot).numpy()
        
        omotion = np.concatenate([otrans, orot, oscale], axis=1)
        
        pose_dict['omotion'] = omotion
        pose_dict['obj_name'] = obj_name
        
        np.savez(path, **pose_dict)
        
        
                
        
        

'''

Amassify module aims to format a data structure adapting blender's smplx-addon tool.

However, for different dataset they have different method.

-AMASS: for amass dataset, the original is Y-up therefore, 

'''


