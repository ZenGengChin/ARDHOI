import numpy as np

import torch
from torch import Tensor

from src.utils.motion_utils.body_model import BodyModel
from src.utils.motion_utils.quaternion import (
    qbetween, qinv, qrot, qbetween_np, qinv_np, qmul_np
)
from src.utils.motion_utils.param_utils import (
    relax_hand_pose,
    t2m_kinematic_chain,
    t2m_full_chain
)

class converter263(object):
    """ convert 263 to amass style:
    """
    def __init__(self,
                 gender:str='neutral',
                 joint_number: int=22) -> None:
        self.bm = BodyModel(bm_fname='deps/body_models/smplx/'+gender+'/model.npz',
                            num_betas=16)
        
        self.rest_pose = self.bm.forward(root_orient=torch.zeros(1,3),
                                        pose_body=torch.zeros(1, 21*3),
                                        trans=torch.zeros(1, 3)).Jtr # (1, 52, 3)
        
        self._raw_offset_np = self.rest_pose.numpy()[0,:joint_number,:]
        
        self.joint_number = joint_number
        assert self.joint_number in [22, 52]
        self.kinematic_tree = t2m_kinematic_chain if self.joint_number == 22 else t2m_full_chain
        self.face_joint_idx = [2, 1, 17, 16]

    def recover_root_rot_pos(self, data, return_rot_ang=False):
        rot_vel = data[..., 0]
        r_rot_ang = torch.zeros_like(rot_vel).to(data.device)
        '''Get Y-axis rotation from rotation velocity'''
        r_rot_ang[..., 1:] = rot_vel[..., :-1]
        r_rot_ang = torch.cumsum(r_rot_ang, dim=-1)

        r_rot_quat = torch.zeros(data.shape[:-1] + (4,)).to(data.device)
        r_rot_quat[..., 0] = torch.cos(r_rot_ang)
        r_rot_quat[..., 2] = torch.sin(r_rot_ang)

        r_pos = torch.zeros(data.shape[:-1] + (3,)).to(data.device)
        r_pos[..., 1:, [0, 2]] = data[..., :-1, 1:3]
        '''Add Y-axis rotation to root position'''
        r_pos = qrot(qinv(r_rot_quat), r_pos)

        r_pos = torch.cumsum(r_pos, dim=-2)

        r_pos[..., 1] = data[..., 3]

        if return_rot_ang:
            return r_rot_quat, r_pos, r_rot_ang
        return r_rot_quat, r_pos
        
    def recover_from_ric(self, data, joints_num=22):
        r_rot_quat, r_pos = self.recover_root_rot_pos(data)
        positions = data[..., 4:(joints_num - 1) * 3 + 4]
        positions = positions.view(positions.shape[:-1] + (-1, 3))

        '''Add Y-axis rotation to local joints'''
        positions = qrot(qinv(r_rot_quat[..., None, :]).expand(positions.shape[:-1] + (4,)), positions)

        '''Add root XZ to joints'''
        positions[..., 0] += r_pos[..., 0:1]
        positions[..., 2] += r_pos[..., 2:3]

        '''Concate root and joints'''
        positions = torch.cat([r_pos.unsqueeze(-2), positions], dim=-2)

        return positions
    
    
    def inverse_kinematic(self, joints):
        """ make the joint back to the axis angle.

        Args:
            joint (Tensor): Joint of [L, 22, 3]
            joints_num (int, optional): _description_. Defaults to 22.
        """
        '''Get Forward Direction'''
        l_hip, r_hip, sdr_r, sdr_l = self.face_joint_idx
        across1 = joints[:, r_hip] - joints[:, l_hip]
        across2 = joints[:, sdr_r] - joints[:, sdr_l]
        across = across1 + across2
        across = across / np.sqrt((across**2).sum(axis=-1))[:, np.newaxis]
        # print(across1.shape, across2.shape)

        # forward (batch_size, 3)
        forward = np.cross(np.array([[0, 0, 1]]), across, axis=-1)
        forward = forward / np.sqrt((forward**2).sum(axis=-1))[..., np.newaxis]
        '''Get Root Rotation'''
        target = np.array([[0,-1,0]]).repeat(len(forward), axis=0)
        root_quat = qbetween_np(target, forward)

        ''' Add back the 90'''
        print(root_quat)
        root_quat = qmul_np(root_quat, np.array([0.707, 0.707, 0, 0])[np.newaxis,:].repeat(len(forward), axis=0))


        '''Inverse Kinematics'''
        # quat_params (batch_size, joints_num, 4)
        quat_params = np.zeros(joints.shape[:-1] + (4,))
        quat_params[:, 0] = root_quat
        for chain in self.kinematic_tree:
            R = root_quat
            for j in range(len(chain) - 1):
                # (batch, 3)
                u = self._raw_offset_np[chain[j+1]][np.newaxis,...].repeat(len(joints), axis=0)
                # print(u.shape)
                # (batch, 3)
                v = joints[:, chain[j+1]] - joints[:, chain[j]]
                v = v / np.sqrt((v**2).sum(axis=-1))[:, np.newaxis]
                # print(u.shape, v.shape)
                rot_u_v = qbetween_np(u, v)

                R_loc = qmul_np(qinv_np(R), rot_u_v)

                quat_params[:,chain[j + 1], :] = R_loc
                R = qmul_np(R, R_loc)
        return quat_params
    
    def forward_kinematic(self, motion, betas=None):
        """
        Args:
            motion (Tensor): [L, 69]
        Returns:
            joints: joints (L, 52, 3)
        """
        return self.bm.forward(root_orient=motion[..., 3:6],
                               pose_body=motion[..., 6:69],
                               trans=motion[..., :3],
                               betas=betas.expand(motion.shape[0], -1)).Jtr # (1, 52, 3)
        

    def forward_kinematic_mesh(self, motion, betas=None):
        """
        Args:
            motion (Tensor): [L, 69]
        Returns:
            joints: joints (L, )
        """
        hand_pose = torch.tensor([relax_hand_pose]).expand(motion.shape[0],-1)
        return self.bm.forward(root_orient=motion[..., 3:6],
                               pose_body=motion[..., 6:69],
                               trans=motion[..., :3],
                               pose_hand=hand_pose,
                               betas=betas.expand(motion.shape[0], -1)).v
'''
IK is a very complex issue, especially the root rotation, whch is various, and even the interpolation of the quaternion
can't solve this problem, so it is not realistic to convert 263 back to the rotation directly, it has to suffer from 
the ik by Vposer.
'''