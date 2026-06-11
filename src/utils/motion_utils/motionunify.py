import torch
import numpy as np
from torch import Tensor
from src.utils.motion_utils.rotation_conversions import axis_angle_to_matrix
from src.utils.motion_utils.body_model import BodyModel
from src.utils.motion_utils.param_utils import (
    t2m_kinematic_chain, t2m_full_chain, t2m_left_hand_chain, t2m_right_hand_chain, t2m_raw_offsets
)
from typing import List
from src.utils.motion_utils.param_utils import *
from src.utils.motion_utils.quaternion import *
from src.utils.motion_utils.skeleton import Skeleton
import os


n_raw_offsets = torch.from_numpy(t2m_raw_offsets)
kinematic_chain = t2m_kinematic_chain
example_id = "Date07_Sub08_yogamat_28"
# Lower legs
l_idx1, l_idx2 = 5, 8
# Right/Left foot
fid_r, fid_l = [8, 11], [7, 10]
# Face direction, r_hip, l_hip, sdr_r, sdr_l
face_joint_indx = [2, 1, 17, 16]
# l_hip, r_hip
r_hip, l_hip = 2, 1
joints_num = 22
# ds_num = 8
data_dir = './dataset/behave_t2m/new_joints_local'
data_obj_dir = './dataset/behvae/pose_data_behave/'
example_data = np.load(os.path.join(data_dir, example_id + '.npy'))
example_data = example_data.reshape(len(example_data), -1, 3)
example_data = torch.from_numpy(example_data)
tgt_skel = Skeleton(n_raw_offsets, kinematic_chain, 'cpu')
tgt_offsets = tgt_skel.get_offsets_joints(example_data[0])


class MotionUnifier(object):

    def __init__(self, 
                 data_name:str,
                 bm_fname:str,
                 device:str='cpu') -> None:
        
        assert data_name in ['humanml3d', 'omomo', 'behave', 'chairs']
        self.data_name = data_name
        # self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        if data_name in ['omomo', 'behvae', 'chairs']:
            self.bm = BodyModel(bm_fname=bm_fname if bm_fname is not None else 
                                'deps/body_models/smplh/neutral/model.npz').to(self.device)
            
            
            
            
    def amass2joint(self, 
                    amass_motion:Tensor,
                    length: Tensor,
                    style:str='yup',
                    njoint:int=22):
        """ amass style data to 

        Args:
            amass_motion (Tensor | np.array): amass like motion [B, L, 3x(1+J)]
            length (Tensor | List[int] | np.array): length
            style: y-up or z-up
            njoint: int 22 or 52
        """
        assert njoint in [22, 52]
        chain = t2m_kinematic_chain if njoint==22 else t2m_full_chain
        
        B, L, E = amass_motion.shape
        
        amass_motion = amass_motion.reshape(B * L, E)        
        jointxyz = self.bm.forward(trans=amass_motion[:, :3],
                                   root_orient=amass_motion[:,3:6],
                                   pose_body=amass_motion[:, 6:(2+njoint)*3],
                                   pose_hand=None if E < 69 else amass_motion[:,69:]).Jtr
        jointxyz = jointxyz.reshape(B, L, -1)
        jointxyz = self.pad_with_last(jointxyz)
        return jointxyz

    def pad_with_last(self, motion:Tensor, length:Tensor):
        """
        Args:
            motion (Tensor): [B, L, E]
            length (Tensor): [B, ]
        """
        B, L, E = motion.shape
        arange = torch.arange(0, L).unsqueeze(0).repeat(B,1) # B, L
        pad_token = (arange >= length.unsqueeze(0)).bool()
        unpad_token = ~pad_token
        arange = pad_token * (length.unsqueeze(0)-1) + unpad_token * arange
        arange = arange.unsqueeze(2).repeat(1,1,E)
        return torch.gather(input=motion, dim=1, index=arange)
    
    
    def joint2t2m(self, joint:Tensor, length:Tensor, style:str='yup', njoint:int=22,
                  uniform_skeleton:bool=False):
        """ convert joint xyz to t2m 263 representation
        Args:
            joint (Tensor): joint xyz, in the shape of 
            length (Tensor): _description_
            style (str, optional): _description_. Defaults to 'yup'.
            njoin (int, optional): _description_. Defaults to 22.
        """
        trans_matrix = self.get_translate_matrix(style=style)
        joint = joint @ trans_matrix
        
        if uniform_skeleton:
            joint, scale_rt = uniform_skeleton(joint, tgt_offsets)
            

    def omomo2t2m(self, omomo_motion:Tensor, length: Tensor, style:str= 'yup', njoint:int = 22):
        """ Convert omomo data representation to t2m style.

        Args:
            omomo_motion (Tensor | np.array): omomo motion is a y-up AMASS like data, the 
                data is of 

            style (str, optional): omomo's rotation style. Defaults to 'yup'.
                which is the default form of AMASS dataset.
        """
    
        jointxyz = self.amass2joint(amass_motion=omomo_motion, 
                                    length=length)
    
    def get_translate_matrix(self, style:str):
        if style == 'yup':
            return torch.tensor(
                [ [1, 0, 0],
                  [0, 0, 1],
                  [0, -1, 0]
                ]).to(self.device)
        elif style == 'zup':
            return torch.tensor(
                [ [1, 0, 0],
                  [0, 1, 0],
                  [0, 0, 1]
                ]).to(self.device)
        elif style in ['ydown'] or style in ['amass', 'omomo']:
            return torch.tensor(
                [ [1, 0, 0],
                  [0, 0, -1],
                  [0, 1, 0]
                ]).to(self.device)
        elif style in ['zdown', 'behave']:
            return torch.tensor(
                [ [1, 0, 0],
                  [0, -1, 0],
                  [0, 0, -1]
                ]).to(self.device)
        elif style == 'humanml':
            return torch.tensor(
                [ [1, 0, 0],
                  [0, 0, 1],
                  [0, 1, 0]
                ]).to(self.device)
        else: 
            raise NotImplementedError
        
def uniform_skeleton(positions, target_offset):
    src_skel = Skeleton(n_raw_offsets, kinematic_chain, 'cpu')
    src_offset = src_skel.get_offsets_joints(torch.from_numpy(positions[0]))
    src_offset = src_offset.numpy()
    tgt_offset = target_offset.numpy()
    # print(src_offset)
    # print(tgt_offset)
    '''Calculate Scale Ratio as the ratio of legs'''
    src_leg_len = np.abs(src_offset[l_idx1]).max() + np.abs(src_offset[l_idx2]).max()
    tgt_leg_len = np.abs(tgt_offset[l_idx1]).max() + np.abs(tgt_offset[l_idx2]).max()

    scale_rt = tgt_leg_len / src_leg_len
    # print(scale_rt)
    src_root_pos = positions[:, 0]
    tgt_root_pos = src_root_pos * scale_rt

    '''Inverse Kinematics'''
    quat_params = src_skel.inverse_kinematics_np(positions, face_joint_indx)
    # print(quat_params.shape)

    '''Forward Kinematics'''
    src_skel.set_offset(target_offset)
    new_joints = src_skel.forward_kinematics_np(quat_params, tgt_root_pos)
    return new_joints, scale_rt

def process_file(positions, positions_obj, feet_thre):
    '''
    root information (first 3 values) is absolute instead of relative.
    '''
    # (seq_len, joints_num, 3)
    #     '''Down Sample'''
    #     positions = positions[::ds_num]

    # '''Uniform Skeleton'''
    # positions, scale_rt = uniform_skeleton(positions, tgt_offsets)
    

    '''Put on Floor'''
    floor_height = positions.min(axis=0).min(axis=0)[1]
    positions[:, :, 1] -= floor_height
    # --------handle obj rot + trans
    positions_obj[:, 4] -= floor_height
    #     print(floor_height)

    #     plot_3d_motion("./positions_1.mp4", kinematic_chain, positions, 'title', fps=20)

    '''XZ at origin'''
    root_pos_init = positions[0]
    root_pose_init_xz = root_pos_init[0] * np.array([1, 0, 1])
    positions = positions - root_pose_init_xz
    # # --------handle obj rot + trans
    positions_obj[:, 3:] = positions_obj[:, 3:] - root_pose_init_xz




    # # '''Move the first pose to origin '''
    # # root_pos_init = positions[0]
    # # positions = positions - root_pos_init[0]

    # '''All initially face Z+'''
    r_hip, l_hip, sdr_r, sdr_l = face_joint_indx
    across1 = root_pos_init[r_hip] - root_pos_init[l_hip]
    across2 = root_pos_init[sdr_r] - root_pos_init[sdr_l]
    across = across1 + across2
    across = across / np.sqrt((across ** 2).sum(axis=-1))[..., np.newaxis]

    # forward (3,), rotate around y-axis
    forward_init = np.cross(np.array([[0, 1, 0]]), across, axis=-1)
    # forward (3,)
    forward_init = forward_init / np.sqrt((forward_init ** 2).sum(axis=-1))[..., np.newaxis]

    #     print(forward_init)

    target = np.array([[0, 0, 1]])
    root_quat_init = qbetween_np(forward_init, target)
    root_quat_init_for_all = np.ones(positions.shape[:-1] + (4,)) * root_quat_init

    positions_b = positions.copy()

    positions = qrot_np(root_quat_init_for_all, positions)
    # --------handle obj rot + trans
    positions_obj[:, 3:] = qrot_np(root_quat_init_for_all[:, 0], positions_obj[:, 3:])
    '''New ground truth positions'''
    global_positions = positions.copy()


    """ Get Foot Contacts """

    def foot_detect(positions, thres):
        velfactor, heightfactor = np.array([thres, thres]), np.array([3.0, 2.0])
        feet_l_x = (positions[1:, fid_l, 0] - positions[:-1, fid_l, 0]) ** 2
        feet_l_y = (positions[1:, fid_l, 1] - positions[:-1, fid_l, 1]) ** 2
        feet_l_z = (positions[1:, fid_l, 2] - positions[:-1, fid_l, 2]) ** 2
        feet_l_h = positions[:-1,fid_l,1]
        feet_l = (((feet_l_x + feet_l_y + feet_l_z) < velfactor) & (feet_l_h < heightfactor)).astype(np.float32)

        feet_r_x = (positions[1:, fid_r, 0] - positions[:-1, fid_r, 0]) ** 2
        feet_r_y = (positions[1:, fid_r, 1] - positions[:-1, fid_r, 1]) ** 2
        feet_r_z = (positions[1:, fid_r, 2] - positions[:-1, fid_r, 2]) ** 2
        feet_r_h = positions[:-1,fid_r,1]
        feet_r = (((feet_r_x + feet_r_y + feet_r_z) < velfactor) & (feet_r_h < heightfactor)).astype(np.float32)
        return feet_l, feet_r
    #
    feet_l, feet_r = foot_detect(positions, feet_thre)
    # feet_l, feet_r = foot_detect(positions, 0.002)

    '''Quaternion and Cartesian representation'''
    r_rot = None

    def get_rifke(positions):
        '''Local pose'''
        positions[..., 0] -= positions[:, 0:1, 0]
        positions[..., 2] -= positions[:, 0:1, 2]
        '''All pose face Z+'''
        positions = qrot_np(np.repeat(r_rot[:, None], positions.shape[1], axis=1), positions)
        return positions

    def get_quaternion(positions):
        skel = Skeleton(n_raw_offsets, kinematic_chain, "cpu")
        # (seq_len, joints_num, 4)
        quat_params = skel.inverse_kinematics_np(positions, face_joint_indx, smooth_forward=False)

        '''Fix Quaternion Discontinuity'''
        quat_params = qfix(quat_params)
        # (seq_len, 4)
        r_rot = quat_params[:, 0].copy()
        #     print(r_rot[0])
        '''Root Linear Velocity'''
        # (seq_len - 1, 3)
        velocity = (positions[1:, 0] - positions[:-1, 0]).copy()
        #     print(r_rot.shape, velocity.shape)
        velocity = qrot_np(r_rot[1:], velocity)
        '''Root Angular Velocity'''
        # (seq_len - 1, 4)
        r_velocity = qmul_np(r_rot[1:], qinv_np(r_rot[:-1]))
        quat_params[1:, 0] = r_velocity
        # (seq_len, joints_num, 4)
        return quat_params, r_velocity, velocity, r_rot

    def get_cont6d_params(positions):
        skel = Skeleton(n_raw_offsets, kinematic_chain, "cpu")
        # (seq_len, joints_num, 4)
        quat_params = skel.inverse_kinematics_np(positions, face_joint_indx, smooth_forward=True)

        '''Quaternion to continuous 6D'''
        cont_6d_params = quaternion_to_cont6d_np(quat_params)
        # (seq_len, 4)
        r_rot = quat_params[:, 0].copy()
        #     print(r_rot[0])
        '''Root Linear Velocity'''
        # (seq_len - 1, 3)
        velocity = (positions[1:, 0] - positions[:-1, 0]).copy()
        #     print(r_rot.shape, velocity.shape)
        velocity = qrot_np(r_rot[1:], velocity)
        '''Root Angular Velocity'''
        # (seq_len - 1, 4)
        r_velocity = qmul_np(r_rot[1:], qinv_np(r_rot[:-1]))
        # (seq_len, joints_num, 4)
        return cont_6d_params, r_velocity, velocity, r_rot

    cont_6d_params, r_velocity, velocity, r_rot = get_cont6d_params(positions)
    positions = get_rifke(positions)

    '''Root height'''
    root_y = positions[:, 0, 1:2]

    '''Root rotation and linear velocity'''
    # (seq_len-1, 1) rotation velocity along y-axis
    # (seq_len-1, 2) linear velovity on xz plane
    r_velocity = np.arcsin(r_velocity[:, 2:3])
    l_velocity = velocity[:, [0, 2]]
    #     print(r_velocity.shape, l_velocity.shape, root_y.shape)
    root_data = np.concatenate([r_velocity, l_velocity, root_y[:-1]], axis=-1)

    '''Get Joint Rotation Representation'''
    # (seq_len, (joints_num-1) *6) quaternion for skeleton joints
    rot_data = cont_6d_params[:, 1:].reshape(len(cont_6d_params), -1)

    '''Get Joint Rotation Invariant Position Represention'''
    # (seq_len, (joints_num-1)*3) local joint position
    ric_data = positions[:, 1:].reshape(len(positions), -1)

    '''Get Joint Velocity Representation'''
    # (seq_len-1, joints_num*3)
    local_vel = qrot_np(np.repeat(r_rot[:-1, None], global_positions.shape[1], axis=1),
                        global_positions[1:] - global_positions[:-1])
    local_vel = local_vel.reshape(len(local_vel), -1)

    data = root_data
    data = np.concatenate([data, ric_data[:-1]], axis=-1)
    data = np.concatenate([data, rot_data[:-1]], axis=-1)
    #     print(data.shape, local_vel.shape)
    data = np.concatenate([data, local_vel], axis=-1)
    data = np.concatenate([data, feet_l, feet_r], axis=-1)

    return data, global_positions, positions, l_velocity, positions_obj[:-1]


    

def recover_root_rot_pos(data, return_rot_ang=False):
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


def recover_from_rot(data, skeleton, joints_num=22):
    r_rot_quat, r_pos = recover_root_rot_pos(data)

    r_rot_cont6d = quaternion_to_cont6d(r_rot_quat)

    start_indx = 1 + 2 + 1 + (joints_num - 1) * 3
    end_indx = start_indx + (joints_num - 1) * 6
    cont6d_params = data[..., start_indx:end_indx]
    #     print(r_rot_cont6d.shape, cont6d_params.shape, r_pos.shape)
    cont6d_params = torch.cat([r_rot_cont6d, cont6d_params], dim=-1)
    cont6d_params = cont6d_params.view(-1, joints_num, 6)

    positions = skeleton.forward_kinematics_cont6d(cont6d_params, r_pos)

    return positions


def recover_from_ric(data, joints_num=22):
    r_rot_quat, r_pos = recover_root_rot_pos(data)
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

