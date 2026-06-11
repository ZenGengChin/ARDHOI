import torch
import numpy as np
import joblib
from torch import nn, Tensor
from src.utils.motion_utils.body_model import BodyModel

import os
from src.utils.motion_utils.rotation_conversions import quaternion_to_axis_angle
from src.utils.motion_utils.motionunify import recover_from_ric

class joint_loss(torch.nn.Module):
    def __init__(self, dataset:str='omomo', normed:bool=True,
                 rotation_style:str='axis_angle') -> None:
        super(joint_loss, self).__init__()

        self.dataset = dataset
        self.normed = normed
        
        self.rotation_style = rotation_style
        
        
        if self.rotation_style in  ['axis_angle']:
            self.d = 3
        elif self.rotation_style in ['quaternion']:
            self.d = 4
        elif self.rotation_style in ['rot6d']:
            self.d = 6
        elif self.rotation_style in ['matrix']:
            self.d = 9
        
        self.num_joint = 22

        
        self.bm = BodyModel(bm_fname='deps/body_models/smplx/'+'neutral'+'/model.npz',
                            num_betas=16)
        
        for p in self.bm.parameters():
            p.requires_grad = False
        
        if self.dataset == 'omomo':
            self.norm_dict = joblib.load(
                os.path.join('dataset/omomo', 'omomo_mean_max_mena_std_file_' + self.rotation_style + 
                ('_ypos' if False else '') + ('' if self.normed else '_denormed') + '.p')
            )


            self.norm_dict['motion'] = {
                'mean': np.concatenate([
                    self.norm_dict['trans']['mean'],
                    self.norm_dict['root_orient']['mean'] if self.normed else np.zeros([self.d,]),
                    self.norm_dict['pose_body']['mean'] if self.normed else np.zeros([self.d * 21,])
                ], axis=-1),
                'std': np.concatenate([
                    self.norm_dict['trans']['std'],
                    self.norm_dict['root_orient']['std'] if self.normed else np.ones([self.d,]),
                    self.norm_dict['pose_body']['std'] if self.normed else np.ones([self.d*21,])
                ], axis=-1)
            }
        elif self.dataset == 'omomo_aug':
            if not self.normed: # omomo_aug only
                self.norm_dict = {
                    'mean': np.load('./dataset/omomo/Mean.npy')[:69],
                    'std': np.load('./dataset/omomo/Std.npy')[:69]
                }
            else: # omomo_aug use smplmean
                self.norm_dict = {
                    'mean': np.load('./dataset/omomo/SMPLMean.npy')[:69],
                    'std': np.load('./dataset/omomo/SMPLStd.npy')[:69]
                }
                
        elif self.dataset in ['behave_t2m', 'omomo263', 'behave']:
            
            self.norm_dict = {
                'mean': np.load('./dataset/HumanML3D/Mean.npy'),
                'std': np.load('./dataset/HumanML3D/Std.npy')
            }
        
        
        # self.loss_fn = nn.L1Loss()
        self.loss_fn = nn.L1Loss()
        
    def forward(self, feature:Tensor, gt_feature:Tensor):
        """
        Args:
            feature (Tensor): [B, L, E]
            gt_joint: (Tensor): [B, L, 3] long
        """
        B, L, E = feature.shape
        if self.dataset == 'omomo':
            # denorm trans poses data, E = 69
            feature = feature * torch.tensor(self.norm_dict['motion']['std']).to(feature.device).to(feature.dtype) + \
                torch.tensor(self.norm_dict['motion']['mean']).to(feature.device).to(feature.dtype)
            gt_feature = gt_feature * torch.tensor(self.norm_dict['motion']['std']).to(feature.device).to(feature.dtype) + \
                torch.tensor(self.norm_dict['motion']['mean']).to(feature.device).to(feature.dtype)
                
            # translate to axis_angle
            
            if self.rotation_style == 'quaternion':
                aa = quaternion_to_axis_angle(feature[:,:,3:].reshape(B,L,self.num_joint, 4)).reshape(B,L,3*self.num_joint)
                gt_aa = quaternion_to_axis_angle(gt_feature[:,:,3:].reshape(B,L,self.num_joint, 4)).reshape(B,L, 3*self.num_joint)
                feature = torch.cat([feature[...,:3], aa], dim=-1)
                gt_feature = torch.cat([gt_feature[...,:3], gt_aa], dim=-1)
                
        
            
            pred_joint = self.bm.forward(
                trans=feature[:,:,:3].reshape(B*L, 3),
                root_orient=feature[:,:,3:6].reshape(B*L, 3),
                pose_body=feature[:,:,6:].reshape(B*L, (self.num_joint-1)*3)
            ).Jtr[:,:22,:]
            
            gt_joint = self.bm.forward(
                trans=gt_feature[:,:,:3].reshape(B*L, 3),
                root_orient=gt_feature[:,:,3:6].reshape(B*L, 3),
                pose_body=gt_feature[:,:,6:].reshape(B*L, (self.num_joint-1)*3)
            ).Jtr[:,:22,:]
            
        elif self.dataset == 'omomo_aug':
            feature = feature * torch.tensor(self.norm_dict['std']).to(feature.device).to(feature.dtype) + \
                torch.tensor(self.norm_dict['mean']).to(feature.device).to(feature.dtype)
            gt_feature = gt_feature * torch.tensor(self.norm_dict['std']).to(feature.device).to(feature.dtype) + \
                torch.tensor(self.norm_dict['mean']).to(feature.device).to(feature.dtype)
                
            pred_joint = self.bm.forward(
                trans=feature[:,:,:3].reshape(B*L, 3),
                root_orient=feature[:,:,3:6].reshape(B*L, 3),
                pose_body=feature[:,:,6:].reshape(B*L, (self.num_joint-1)*3)
            ).Jtr[:,:22,:]
            
            gt_joint = self.bm.forward(
                trans=gt_feature[:,:,:3].reshape(B*L, 3),
                root_orient=gt_feature[:,:,3:6].reshape(B*L, 3),
                pose_body=gt_feature[:,:,6:].reshape(B*L, (self.num_joint-1)*3)
            ).Jtr[:,:22,:]
        
            
        elif self.dataset in ['behave_t2m', 'omomo263', 'behave']:
            feature = feature * torch.tensor(self.norm_dict['std']).to(feature.device).to(feature.dtype) + \
                torch.tensor(self.norm_dict['mean']).to(feature.device).to(feature.dtype)
            gt_feature = gt_feature * torch.tensor(self.norm_dict['std']).to(feature.device).to(feature.dtype) + \
                torch.tensor(self.norm_dict['mean']).to(feature.device).to(feature.dtype)
            
            pred_joint = recover_from_ric(feature)
            gt_joint = recover_from_ric(gt_feature)
            
        
        return self.loss_fn(gt_joint, pred_joint)
        
            