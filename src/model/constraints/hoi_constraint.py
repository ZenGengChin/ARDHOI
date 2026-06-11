import torch


from torch import nn, Tensor
import numpy as np
from src.utils.motion_utils.motionunify import recover_from_ric
from torch.nn.functional import l1_loss

from src.utils.motion_utils.rotation_conversions import rotation_6d_to_matrix, axis_angle_to_matrix
from src.utils.motion_utils.body_model import BodyModel

class HOILoss(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        
        self.cfg = cfg
        
        
        self.dataset = cfg.data.name
        
        if self.dataset == 'omomo263hoi':
            self.mean = np.load('dataset/omomo/omomohoi_6d_mean.npy')
            self.std = np.load('dataset/omomo/omomohoi_6d_std.npy')
        
        elif self.dataset == 'behave_t2m':
            self.mean = np.load('dataset/omomo/omomohoi_6d_mean.npy')
            self.std = np.load('dataset/omomo/omomohoi_6d_std.npy')
            
        elif self.dataset == 'behave':
            self.mean = np.load('dataset/omomo/SMPLMean.npy') # canonic of course
            self.std = np.load('dataset/omomo/SMPLStd.npy')
            
        elif self.dataset == 'omomo':
            self.mean = np.load('dataset/omomo/Mean.npy') # canonic of course
            self.std = np.load('dataset/omomo/Std.npy')
            
        self.bm = BodyModel(bm_fname='deps/body_models/smplx/'+'neutral'+'/model.npz',
                            num_betas=16)
        
        for p in self.bm.parameters():
            p.requires_grad = False
            
            
        self.lambda_vel = 0 if not hasattr(cfg, 'lambda_hvel') else cfg.lambda_hvel
        self.lambda_joint = 0 if not hasattr(cfg, 'lambda_joint') else cfg.lambda_joint
        self.lambda_ovel = 0 if not hasattr(cfg, 'lambda_ovel') else cfg.lambda_ovel
        self.lambda_dm = 0 if not hasattr(cfg, 'lambda_dm') else cfg.lambda_dm
        self.lambda_omotion = 0 if not hasattr(cfg, 'lambda_omotion') else cfg.lambda_omotion
        
    
    def forward(self, feature:Tensor, feature_gt:Tensor, point_cloud:Tensor=None):
        """
        Args:
            feature (Tensor): [B, L, E]
            feature_gt (Tensor): [B, L, E]
        """
        
        '''Denorm First'''
        B, L, E = feature.shape
        feature = feature * torch.tensor(self.std[:E]).to(feature.device).to(feature.dtype) + \
            torch.tensor(self.mean[:E]).to(feature.device).to(feature.dtype)
        feature_gt = feature_gt * torch.tensor(self.std[:E]).to(feature.device).to(feature.dtype) + \
            torch.tensor(self.mean[:E]).to(feature.device).to(feature.dtype)
        
        
        if self.dataset == 'omomo263hoi':
            joint = recover_from_ric(feature)
            joint_gt = recover_from_ric(feature_gt)
            

            
        elif self.dataset == 'omomo' or self.dataset == 'behave':
            joint = self.bm.forward(trans=feature[...,:3].reshape(B*L,-1), 
                                    root_orient=feature[...,3:6].reshape(B*L,-1),
                                    pose_body=feature[...,6:69].reshape(B*L,-1)).Jtr[:,:22,:]
            joint_gt = self.bm.forward(trans=feature_gt[...,:3].reshape(B*L,-1), 
                                       root_orient=feature_gt[...,3:6].reshape(B*L,-1),
                                       pose_body=feature_gt[...,6:69].reshape(B*L,-1)).Jtr[:,:22,:]
            
            joint = joint.reshape(B, L, 22, 3)
            joint_gt = joint_gt.reshape(B, L, 22, 3)
            
            
        vel = joint[:,1:] - joint[:,:-1]
        vel_gt = joint_gt[:,1:] - joint_gt[:,:-1]
            
        joint_loss = l1_loss(joint, joint_gt)
        vel_loss = l1_loss(vel, vel_gt)
        
        
        if self.dataset == 'omomo263hoi':
            omotion_loss = l1_loss(feature[...,263:], feature_gt[...,263:])
            ovel_loss = l1_loss(feature[:,1:,:263]-feature[:,:-1,:263], 
                                feature_gt[:,1:,:263]-feature_gt[:,:-1,:263])
        elif self.dataset == 'omomo' or self.dataset == 'behave':
            omotion_loss = l1_loss(feature[...,69:], feature_gt[...,69:])
            ovel_loss = l1_loss(feature[:,1:,:69]-feature[:,:-1,:69], 
                                feature_gt[:,1:,:69]-feature_gt[:,:-1,:69])
        
        if point_cloud is not None:
            
            if self.dataset == 'omomo263hoi':
                orot = rotation_6d_to_matrix(feature[..., 263+3:])
                orot_gt = rotation_6d_to_matrix(feature[..., 263+3:])
            elif self.dataset == 'omomo' or self.dataset == 'behave':
                orot = axis_angle_to_matrix(feature[..., 69+3:])
                orot_gt = axis_angle_to_matrix(feature[..., 69+3:])
            
            L = orot.shape[1]
            # print(orot.shape, point_cloud.unsqueeze(1).expand(-1,L, -1,-1).shape)
            point_clouds = torch.einsum('blij,blnj->blni', orot, point_cloud.unsqueeze(1).expand(-1,L, -1,-1))
            point_clouds_gt = torch.einsum('blij,blnj->blni', orot_gt, point_cloud.unsqueeze(1).expand(-1,L, -1,-1))
            
            
            
            dist_map = torch.sum(
                (joint.unsqueeze(3) - point_clouds.unsqueeze(2))**2, dim=-1
            )
            
            dist_map_gt = torch.sum(
                (joint_gt.unsqueeze(3) - point_clouds_gt.unsqueeze(2))**2, dim=-1
            )
            
            dm_loss = l1_loss(dist_map_gt, dist_map)
            
        else:
            dm_loss = 0
            
        constraint_loss = self.lambda_joint * +  joint_loss + \
                          self.lambda_dm *  dm_loss  + \
                          self.lambda_omotion *   omotion_loss + \
                          self.lambda_ovel * ovel_loss + \
                          self.lambda_vel * vel_loss
        
        return {
            'constraint_loss': constraint_loss,
            'omotion_loss': omotion_loss,
            'joint_loss': joint_loss,
            'ovel_loss': ovel_loss,
            'vel_loss': vel_loss,
            'dm_loss': dm_loss
        }
        

    