import torch

import numpy as np
import os
from src.utils.motion_utils.body_model import BodyModel 
from src.utils.motion_utils.skeleton import Skeleton
from src.utils.motion_utils.quaternion import *
from src.utils.motion_utils.param_utils import *
from src.utils.motion_utils.motionunify import recover_from_ric, recover_from_rot

from src.utils.motion_utils.rotation_conversions import matrix_to_axis_angle
from tqdm import tqdm
import joblib
import torch

def matrix_to_axis_angle_np(matrix_np):
    matrix = torch.tensor(matrix_np)
    return matrix_to_axis_angle(matrix=matrix).numpy()

if __name__ == '__main__':
    omomopath = './dataset/omomo/'
    omomo_test_raw_file = 'dataset/omomo/test_diffusion_manip_seq_joints24.p'
    omomo_train_raw_file = 'dataset/omomo/train_diffusion_manip_seq_joints24.p'
    
    train_path = os.path.join(omomopath, 'train')
    test_path = os.path.join(omomopath, 'test')
    
    os.makedirs(train_path,exist_ok=True)
    os.makedirs(test_path, exist_ok=True)
    
    omomo_testset_raw = joblib.load(omomo_test_raw_file)
    omomo_trainset_raw = joblib.load(omomo_train_raw_file)
    
    for key in tqdm(list(omomo_testset_raw.keys())):
        data = omomo_testset_raw[key]
        name = data['seq_name']
        data_file = os.path.join(test_path, name + '.npy')
        
        trans = data['trans']
        root_orient = data['root_orient']
        pose_body = data['pose_body']
        obj_trans = data['obj_trans'][:len(trans)].reshape(-1,3)
        obj_rot = matrix_to_axis_angle_np(data['obj_rot'][:len(trans)])
        obj_scale = data['obj_scale'][:len(trans)].reshape(-1,1)
        # print(trans.shape, root_orient.shape, obj_trans.shape, obj_rot.shape, obj_scale.shape)
        offset = trans[0,:2].copy()
        trans[:,:2] = trans[:,:2]-offset
        obj_trans[:,:2] = obj_trans[:,:2]-offset
        data_tensor = np.concatenate(
            [trans, root_orient, pose_body, obj_trans, obj_rot, obj_scale],
            axis=1
        )
        np.save(data_file,data_tensor)
        
    data_all = []
        
    for key in tqdm(list(omomo_trainset_raw.keys())):
        data = omomo_trainset_raw[key]
        name = data['seq_name']
        data_file = os.path.join(train_path, name + '.npy')
        
        trans = data['trans']
        root_orient = data['root_orient']
        pose_body = data['pose_body']
        obj_trans = data['obj_trans'][:len(trans)].reshape(-1,3)
        obj_rot = matrix_to_axis_angle_np(data['obj_rot'][:len(trans)])
        obj_scale = data['obj_scale'][:len(trans)].reshape(-1,1)
        # print(trans.shape, root_orient.shape, obj_trans.shape, obj_rot.shape, obj_scale.shape)
        offset = trans[0,:2].copy()
        trans[:,:2] = trans[:,:2]-offset
        obj_trans[:,:2] = obj_trans[:,:2]-offset
        data_tensor = np.concatenate(
            [trans, root_orient, pose_body, obj_trans, obj_rot, obj_scale],
            axis=1
        )
        np.save(data_file,data_tensor)

        data_all.append(data_tensor)
        
    data_all = np.concatenate(data_all, axis=0)
    
    np.save(os.path.join(omomopath, 'Mean.npy'), np.mean(data_all, axis=0))
    np.save(os.path.join(omomopath, 'Std.npy'), np.std(data_all, axis=0))
    

    

''' OMOMO dataset is consistent of 

69 + 3 + 3 + 1 = 76


'''