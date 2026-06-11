import json
import os
import random

import numpy as np
import torch
from src.utils.motion_utils.quaternion import qmul, qrot, qbetween
from src.utils.motion_utils.rotation_conversions import (
    axis_angle_to_quaternion, quaternion_to_axis_angle, axis_angle_to_matrix,
    quaternion_multiply, quaternion_to_matrix, matrix_to_axis_angle)
from torch.utils.data import Dataset
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
import trimesh
from src.model.backbone.pointnet import pointnet2_cls_ssg

SMPL_GLOBAL_Y_OFFSET = 0.3514


class OMOMO(Dataset):
    def __init__(self, 
                 split:str='train',
                 max_len:int=300,
                 min_len:int=64,
                 augmentation:bool=True, 
                 use_smpl:bool=False,
                 motion_rep:str='aa',
                 rot_rep:str='aa',
                 canonic:bool=False, 
                 clip_size:int=12) -> None:
        super().__init__()
        
        self.mean = np.load('./dataset/omomo/Mean.npy')
        self.std = np.load('./dataset/omomo/Std.npy')
        
        self.use_smpl = use_smpl
        
        if self.use_smpl:
            self.mean = np.load('./dataset/omomo/SMPLMean.npy')
            self.std = np.load('./dataset/omomo/SMPLStd.npy')
        
        self.unit_length = 4
        self.max_len = max_len
        self.min_len = min_len
        
        self.clip_size = clip_size
        
        self.text_dir = './dataset/omomo/omomo_text_anno/'
        self.split = split
        self.data_dir = os.path.join('./dataset/omomo/', self.split)
        
        self.data_file_list = os.listdir(path=self.data_dir)
        
        self.data_list = [] # list of dict 'motion', 'length', 'text'
    
        self.is_augmentation = augmentation
        
        self.canonic = canonic
        if self.canonic:
            self.is_augmentation == False
        
        

        self.pointnet = pointnet2_cls_ssg.get_model(num_class=40,
                                                    normal_channel=False)
        self.pointnet.load_state_dict(
            torch.load('deps/pointnet/classification/pointnet2_ssg_wo_normals/checkpoints/best_model.pth')['model_state_dict']
        )
        # obj file:
        self.mesh_dir = 'dataset/omomo/rescaled_objects'
        
        self.point_dict = {}
        
        for obj_file in os.listdir(self.mesh_dir):
            obj_mesh = trimesh.load(os.path.join(self.mesh_dir, obj_file))
            obj_name = str(obj_file)[:-4]
            point, _ = trimesh.sample.sample_surface(obj_mesh, 256)
            point = np.array(point)
            point_feature = self.pointnet.encode(
                xyz=torch.tensor(point).unsqueeze(0).permute(0,2,1).float()).squeeze().detach().numpy()
            
            self.point_dict.update({obj_name: {'point':point, 'feature':point_feature}})
        

    
        for data_file in tqdm(self.data_file_list):
            motion = np.load(os.path.join(self.data_dir, data_file))
            if len(motion) < min_len:
                continue
            
            if len(motion) > self.max_len:
                motion = motion[:self.max_len]
            
                            
            text = self.get_text(data_file[:-4])
            if text == '':
                continue
            length = motion.shape[0]
            obj_name = data_file.split('_')[1]
            
            if self.is_augmentation:
                motion = self.augmentation(data=motion)
            elif self.canonic:
                motion = self.canonize(data=motion)
            
            self.data_list.append(
                {
                    'motion': motion,
                    'length': length,
                    'text': text,
                    'obj_name': obj_name,
                    'seq_name': data_file[:-4],
                    'point_cloud': self.point_dict[obj_name]['point'],
                    'point_feature': self.point_dict[obj_name]['feature']
                    
                }
            )
    
    
    def __getitem__(self, index):
        
        data = self.data_list[index]
        
        motion = data['motion']
        m_length = data['length']
        obj_name = data['obj_name']
        point_feature = data['point_feature']
        point_cloud = data['point_cloud']
        
        coin2 = np.random.choice(['single', 'single', 'double'])
        if coin2 == 'double':
            m_length = (m_length // self.unit_length - 1) * self.unit_length
        elif coin2 == 'single':
            m_length = (m_length // self.unit_length) * self.unit_length
        idx = random.randint(0, len(motion) - m_length)
        motion = motion[idx:idx+m_length]
        
        if m_length < self.max_len:
            motion = np.concatenate([motion,
                                     np.ones((self.max_len - m_length, motion.shape[1])) * self.mean
                                     ], axis=0)
        
        p_motion = self.positive_sample(motion=motion)
        n_motion = self.negative_sample(motion=motion)

        "Z Normalization"
        motion = (motion - self.mean) / (self.std + 1e-6) # There are some 0 values
        p_motion = (p_motion - self.mean) / (self.std + 1e-6)
        n_motion = (n_motion - self.mean) / (self.std + 1e-6)
        
        if m_length < self.max_len:
            p_motion[m_length: self.max_len,:] = 0
            n_motion[m_length: self.max_len,:] = 0

        text = data['text']
        
        return {'motion': motion, 'length': m_length, 'text': text , 'obj_name':obj_name, 
                'point_feature':point_feature, 'point_cloud':point_cloud,
                'p_motion': p_motion, 'n_motion': n_motion}
    
    def __len__(self):
        return self.data_list.__len__()
    
    def denorm(self, data):
        return data * self.std[:data.shape[-1]] + self.mean[:data.shape[-1]]

    def norm(self, data):
        return (data - self.mean) * self.std
    
    
    def positive_sample(self, motion:np.ndarray):
        """
        Args:
            motion (numpy): [L, E]
        """
        L, E = motion.shape
        positive_offset = np.zeros((L // self.clip_size, 1, E))
        positive_offset[:,:,69:69+3] = np.random.randn(L // self.clip_size, 1, 3) * 0.01 # for trans
        positive_sample = motion.copy().reshape(L // self.clip_size, -1, E) + positive_offset
        
        return positive_sample.reshape(L, E)
        
        
        
    def negative_sample(self, motion:np.ndarray):
        L, E = motion.shape
        negative_offset = np.zeros((L // self.clip_size, 1, E))
        negative_offset[:,0,69:69+3] = self.sample_negative_value(
            shape=(L // self.clip_size, 3),
            lower=0.05, upper=0.3)
        negative_offset[:,:,69+3:69+3+3] = np.random.randn(L // self.clip_size, 1, 3) * 0.3
        
        negative_sample = motion.copy().reshape(L // self.clip_size, -1, E) + negative_offset
        
        return negative_sample.reshape(L,E)
        
        
    def sample_negative_value(self, shape, lower:float=0.05, upper:float=0.2):
        L, E = shape
        total_samples = L * E
        
        lower_range_samples = np.random.uniform(-upper, -lower, size=total_samples // 2)
        upper_range_samples = np.random.uniform(lower, upper, size=total_samples // 2)
        
        combined_samples = np.concatenate((lower_range_samples, upper_range_samples))
        
        np.random.shuffle(combined_samples)
        result = combined_samples.reshape(L, E)
        
        return result
    
    
    def recalculate_mean_std(self):
        """ Since we need to calculate the 

        Args:
            data (_type_): _description_
        """
    
    def augmentation(self, data):
        """ 1. Add a small x-y offset
            2. Rotation a small anglein x-y offset

        Args:
            data (np.array): [L, 77]
        """
        L, E = data.shape
        self.aug_radius = 0.1
        
        theta = np.random.uniform(-np.pi, np.pi)
        w = np.cos(theta / 2)
        x = 0
        z = np.sin(theta / 2)
        y = 0
        quat_offset = torch.tensor([w, x, y, z]).reshape(1,4)
        quat_offset = torch.tile(quat_offset, (L,1))
        
        trans_q_offset=torch.tile(torch.tensor([w, x, y, z]).reshape(1,4), (L,1))
        
        quat_origin = axis_angle_to_quaternion(torch.tensor(data[:,3:6]))
        quat_origin = qmul(quat_offset, quat_origin)
        
        '''For obj rot'''
        
        obj_quaternion = axis_angle_to_quaternion(torch.tensor(data[:,72:75]))
        obj_quaternion = qmul(quat_offset, obj_quaternion)
        
        data[:,:3] = qrot(trans_q_offset, torch.tensor(data[:,:3]))
        
        
        smpl_global_position = np.array([0, -SMPL_GLOBAL_Y_OFFSET, 0])
        
        data[:, 69:72] -= smpl_global_position
        
        data[:,69:72] = qrot(trans_q_offset, torch.tensor(data[:,69:72])) # can't do such rotation
        
        data[:,69:72] += smpl_global_position
        
        
        data[:,3:6] = quaternion_to_axis_angle(quat_origin)
        data[:,72:75] = quaternion_to_axis_angle(obj_quaternion)
        
        xy_offset = np.tile((np.random.randn(2) * self.aug_radius).reshape(1,2), (L,1))
        data[:,:2] += xy_offset  # human xy
        data[:,69:71] += xy_offset  # human xy
        return data
    
    
    def canonize(self, data):
        """ Omomo's original direction of face is not fixed, and it may need to look to the y + to 
            be accustomed to HumanML3D.
            
            data: Lx75
        """
        new_root_orient, rot_matrix = self._offset_substract(
            torch.tensor(data[:,3:6]))
        
        data[:,3:6] = new_root_orient.numpy()
        
        data[:,:3] = torch.matmul(
            input=rot_matrix,
            other=torch.tensor(data[:,:3]).unsqueeze(-1)
            ).squeeze(-1).numpy()
        
        data[:,72:75] = matrix_to_axis_angle(torch.matmul(
            input=rot_matrix,
            other=axis_angle_to_matrix(torch.tensor(data[:,72:75])))).numpy()
                    
        data[:,70] += SMPL_GLOBAL_Y_OFFSET
        data[:,69:72] = torch.matmul(
            input=rot_matrix,
            other=torch.tensor(data[:,69:72]).unsqueeze(-1)
        ).squeeze(-1).numpy()
        data[:,70] -= SMPL_GLOBAL_Y_OFFSET
        return data
            
            
    def _offset_substract(self, data):
        """ This is used to make the denormed motion data towards a fixed direction y+.

        Args:
            data (dict or tensor): un normalized data dict or tensor (..., L, data)
                    The data should be of axis angle instead of other any form

        Returns:
            data : data towards to y+
        """
        
        if type(data) is dict:
            root_pose = data['root_orient'][:,:3]
        else:
            root_pose = data[:,:3]            
        y_neg_vec = torch.tensor([0., -1., 0.]).to(root_pose.device).to(root_pose.dtype)
        y_root_transform = axis_angle_to_matrix(root_pose[..., 0:1,:])[..., :,2].squeeze(0) 
        # set z to be zero
        y_root_transform[2] = 0
        projection = y_root_transform
        adjust_quat = qbetween(projection, y_neg_vec)
        adjust_quat = adjust_quat.expand(list(root_pose.shape[:-1]) + [4])
        adjust_matrix = quaternion_to_matrix(adjust_quat)
        root_pose_to_y_quat = quaternion_multiply(a = adjust_quat,
                                                  b = axis_angle_to_quaternion(root_pose))
        root_pose = quaternion_to_axis_angle(root_pose_to_y_quat)
        if type(data) is dict:
            data['root_orient'][:,:3] = root_pose
        else:
            data[:,:3] = root_pose
        return data, adjust_matrix

        
        
        
    
    def get_text(self, seq_name):
        # seq_name = str(data['seq_name'])
        # under_score_idx = seq_name.rfind('_')
        # seq_name = seq_name
        try:
            with open(os.path.join(self.text_dir, seq_name + '.json'), 'r') as text_file:
                text_dict = json.load(text_file)
            text = list(text_dict.values())[0]
        except Exception as e:
            # print(e)
            text = ''
        return text
    

def omomo_fn(batch):
    motion = torch.stack([torch.tensor(b['motion']) for b in batch],dim=0).float()
    length = torch.tensor([int(b['length']) for b in batch]).long()
    text = [b['text'] for b in batch]
    obj_name = [b['obj_name'] for b in batch]
    point_feature =  torch.stack([torch.tensor(b['point_feature']) for b in batch],dim=0).float()
    point_cloud =  torch.stack([torch.tensor(b['point_cloud']) for b in batch],dim=0).float()
    
    p_motion = torch.stack([torch.tensor(b['p_motion']) for b in batch],dim=0).float()
    n_motion = torch.stack([torch.tensor(b['n_motion']) for b in batch],dim=0).float()
    
    return {'motion':motion, 'length':length, 'text':text, 
            'obj_name':obj_name, 
            'point_feature': point_feature, # [B, 1024]
            'point_cloud': point_cloud,
            'p_motion': p_motion,
            'n_motion': n_motion
            }