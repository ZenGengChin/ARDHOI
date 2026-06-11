from src.utils.data_utils.rotation2xyz import Rotation2xyz
import numpy as np
from trimesh import Trimesh
import trimesh
import os
import torch
from src.utils.motion_utils.j2s import joints2smpl
from scipy.spatial.transform import Rotation


class npy2obj:
    def __init__(self, npy_path, sample_idx, rep_idx, device=0, cuda=True, if_color=False):
        self.npy_path = npy_path
        self.motions = np.load(self.npy_path, allow_pickle=True)
        if self.npy_path.endswith('.npz'):
            self.motions = self.motions['arr_0']
        self.motions = self.motions[None][0]
        self.rot2xyz = Rotation2xyz(device='cpu')
        self.faces = self.rot2xyz.smpl_model.faces
        self.bs, self.njoints, self.nfeats, self.nframes = self.motions['motion'].shape
        self.opt_cache = {}
        self.sample_idx = sample_idx
        self.total_num_samples = self.motions['num_samples']
        self.rep_idx = rep_idx
        self.absl_idx = self.rep_idx*self.total_num_samples + self.sample_idx
        self.num_frames = self.motions['motion'][self.absl_idx].shape[-1]
        self.j2s = joints2smpl(num_frames=self.num_frames, device_id=device, cuda=cuda)


        if self.nfeats == 3:
            print(f'Running SMPLify For sample [{sample_idx}], repetition [{rep_idx}], it may take a few minutes.')
            motion_tensor, opt_dict = self.j2s.joint2smpl(self.motions['motion'][self.absl_idx].transpose(2, 0, 1))  # [nframes, njoints, 3]
            self.motions['motion'] = motion_tensor.cpu().numpy()
        elif self.nfeats == 6:
            self.motions['motion'] = self.motions['motion'][[self.absl_idx]]
        self.bs, self.njoints, self.nfeats, self.nframes = self.motions['motion'].shape
        self.real_num_frames = self.motions['lengths'][self.absl_idx]



        self.vertices = self.rot2xyz(torch.tensor(self.motions['motion']), mask=None,
                                     pose_rep='rot6d', translation=True, glob=True,
                                     jointstype='vertices',
                                     # jointstype='smpl',  # for joint locations
                                     vertstrans=False)
        self.root_loc = self.motions['motion'][:, -1, :3, :].reshape(1, 1, 3, -1)
        self.vertices += self.root_loc
        # put one the floor y = 0
        floor_height = self.vertices[0].min(0)[0].min(-1)[0][1]
        self.vertices[:, :, 1] -= floor_height

        if if_color and 'h_contact' in self.motions.keys():
        #     self.colors = np.load('./gt_files/hc_Date01_Sub01_backpack_back.npy'.format(self.motions['obj_name'][0]))
        #     self.colors = np.stack([self.colors, self.colors, self.colors, np.ones_like(self.colors)], axis=1).astype(np.int8) * 255
        # else:
            posa_path= '/work/vig/yimingx/POSA/mesh_ds/downsample.npy'
            choose = np.load(posa_path)
            self.contact_idxs = np.zeros((self.bs, self.vertices.shape[1], self.nframes), dtype=np.int8)
            self.contact_idxs[:, choose, :] = self.motions['h_contact'][self.absl_idx].astype(np.int8)

            self.colors = np.zeros((self.bs, self.vertices.shape[1], 4, self.nframes), dtype=np.int8)
            colors = self.motions['h_contact'][self.absl_idx].astype(np.int8) * 255
            colors = np.stack([colors, colors, colors, np.ones_like(colors)], axis=2)
            self.colors[:, choose, :, :] = colors
        else:
            self.colors = None 
        
    def get_vertices(self, sample_i, frame_i):
        return self.vertices[sample_i, :, :, frame_i].squeeze().tolist()
    
    def get_colors(self, sample_i, frame_i):
        if self.colors is None:
            return None
        else:
            return self.colors[sample_i, ..., frame_i].tolist()

    def get_trimesh(self, sample_i, frame_i):
        self.get_vertices(sample_i, frame_i)
        return Trimesh(vertices=self.get_vertices(sample_i, frame_i),
                       faces=self.faces,
                       vertex_colors=self.get_colors(sample_i, frame_i))

    def save_obj(self, save_path,  frame_i):
        mesh = self.get_trimesh(0, frame_i)
        with open(save_path, 'w') as fw:
            mesh.export(fw, 'obj')
        return save_path
    
    def save_ply(self, save_path, frame_i):
        mesh = self.get_trimesh(0, frame_i)
        mesh.export(save_path)
        return save_path
    
    def save_npy(self, save_path):
        # print(f"motion: { type(self.motions['motion'])} frame : {self.real_num_frames}  vet {type(self.vertices.detach().cpu().numpy())}")
        data_dict = {
            'motion': self.motions['motion'][0, :, :, :self.real_num_frames],
            'thetas': self.motions['motion'][0, :-1, :, :self.real_num_frames],
            'root_translation': self.motions['motion'][0, -1, :3, :self.real_num_frames],
            'faces': self.faces,
            'vertices': self.vertices[0, :, :, :self.real_num_frames].detach().cpu().numpy(),
            # 'contact_idx': self.contact_idxs[0, :, :self.real_num_frames],
            'contact_idx': None,
            'text': self.motions['text'][0],
            'length': self.real_num_frames,
        }
        np.save(save_path, data_dict)


        # # Conversion of data to .pkl file for 'softcat477/SMPL-to-FBX/' 
        # # Change 'FbxTime.eFrames60's in SMPL-to-FBX/FbxReadWriter.py to 'FbxTime.eFrames30'
        # # Known issues: Glitches below 30 fps exports in 'softcat477/SMPL-to-FBX/' (20 fps expected)
        # import utils.rotation_conversions as geometry
        # i = range(self.real_num_frames)
        # poses_raw = []
        # latest = None
        # for idx, x in np.ndenumerate(np.array(torch.flatten(geometry.matrix_to_axis_angle(geometry.rotation_6d_to_matrix(torch.tensor(self.motions['motion'][0, :-1, :, i])))))):
        #     poses_raw.append(x)
        #     latest = x
        # smpl_poses = np.array(poses_raw).reshape(self.real_num_frames, 72)
        # trans_raw = []
        # latest = None
        # for idx, x in np.ndenumerate(self.motions['motion'][0, -1, :3, i]):   
        #     trans_raw.append(x)
        #     latest = x
        # smpl_trans = np.array(trans_raw).reshape(self.real_num_frames, 3)*np.array([100, 1, 100])     

        # data_dict2 = {'smpl_poses': smpl_poses,'smpl_trans': smpl_trans,}
        # import pickle
        # with open(save_path +".pkl", 'wb') as pickle_file:
        #     pickle.dump(data_dict2, pickle_file)     
        # # End of Conversion of data to .pkl file for 'softcat477/SMPL-to-FBX/'


# path to the simplified mesh used for registration
simplified_mesh = {
    "backpack":"backpack/backpack_f1000.ply",
    'basketball':"basketball/basketball_f1000.ply",
    'boxlarge':"boxlarge/boxlarge_f1000.ply",
    'boxtiny':"boxtiny/boxtiny_f1000.ply",
    'boxlong':"boxlong/boxlong_f1000.ply",
    'boxsmall':"boxsmall/boxsmall_f1000.ply",
    'boxmedium':"boxmedium/boxmedium_f1000.ply",
    'chairblack': "chairblack/chairblack_f2500.ply",
    'chairwood': "chairwood/chairwood_f2500.ply",
    'monitor': "monitor/monitor_closed_f1000.ply",
    'keyboard':"keyboard/keyboard_f1000.ply",
    'plasticcontainer':"plasticcontainer/plasticcontainer_f1000.ply",
    'stool':"stool/stool_f1000.ply",
    'tablesquare':"tablesquare/tablesquare_f2000.ply",
    'toolbox':"toolbox/toolbox_f1000.ply",
    "suitcase":"suitcase/suitcase_f1000.ply",
    'tablesmall':"tablesmall/tablesmall_f1000.ply",
    'yogamat': "yogamat/yogamat_f1000.ply",
    'yogaball':"yogaball/yogaball_f1000.ply",
    'trashbin':"trashbin/trashbin_f1000.ply",
    'clothesstand':"clothesstand_cleaned_simplified.obj",
    'floorlamp':"floorlamp_cleaned_simplified.obj",
    'tripod':"tripod_cleaned_simplified.obj",
    'whitechair':"whitechair_cleaned_simplified.obj",
    'woodchair':"woodchair_cleaned_simplified.obj"
}


class npy2obj_object:
    def __init__(self, npy_path, obj_path, sample_idx, rep_idx, device=0, cuda=True, if_color=False):
        self.npy_path = npy_path
        self.motions = np.load(self.npy_path, allow_pickle=True)
        if self.npy_path.endswith('.npz'):
            self.motions = self.motions['arr_0']
        self.motions = self.motions[None][0]
        self.bs, _, self.nfeats, self.nframes = self.motions['motion_obj'].shape

        self.sample_idx = sample_idx
        self.total_num_samples = self.motions['num_samples']
        self.rep_idx = rep_idx
        self.absl_idx = self.rep_idx*self.total_num_samples + self.sample_idx
        self.num_frames = self.motions['motion_obj'][self.absl_idx].shape[-1]

        if len( self.motions['obj_name'][0].split('_'))>2:
            obj_name = [b.split('_')[2] for b in self.motions['obj_name']]
        else:
            obj_name = [b for b in self.motions['obj_name']]
        self.motions['motion_obj'] = self.motions['motion_obj']
        self.vertices, self.faces = self.pose2mesh(self.motions['motion_obj'], obj_path, obj_name)
        # self.j2s = joints2smpl(num_frames=self.num_frames, device_id=device, cuda=cuda)
    
        self.real_num_frames = self.motions['lengths'][self.absl_idx]


        if if_color and 'o_contact' in self.motions.keys():
        #     self.colors = np.load('./gt_files/oc_Date01_Sub01_backpack_back.npy'.format(self.motions['obj_name'][0]))
        #     self.colors = np.stack([self.colors, self.colors, self.colors, np.ones_like(self.colors)], axis=1).astype(np.int8) * 255
        # else:
            # assume batchsize = 1
            # TODO  support any batch_size 
            obj_sample_path = '/work/vig/yimingx/behave_obj_sample/{}.npy'.format(self.motions['obj_name'][self.absl_idx])
            choose = np.load(obj_sample_path)

            self.contact_idxs = np.zeros((self.bs, self.vertices[self.absl_idx].shape[0], self.nframes), dtype=np.int8)
            self.contact_idxs[:, choose, :] = self.motions['o_contact'][self.absl_idx].astype(np.int8)

            self.colors = np.zeros((self.bs, self.vertices[self.absl_idx].shape[0], 4, self.nframes), dtype=np.int8)
            colors = self.motions['o_contact'][self.absl_idx].astype(np.int8) * 255
            colors = np.stack([colors, colors, colors, np.ones_like(colors)], axis=2)
            self.colors[:, choose, :, :] = colors
        else:
            self.colors = None

    def pose2mesh(self, motion_obj, obj_path, obj_name):
        vertices_list = []
        faces_list = []
        for b in range(self.bs):
            mesh_path = os.path.join(obj_path, simplified_mesh[obj_name[b]])
            temp_simp = trimesh.load(mesh_path)
            # vertices = temp_simp.vertices * 0.16
            vertices = temp_simp.vertices
            faces = temp_simp.faces
            # center the meshes
            center = np.mean(vertices, 0)
            vertices -= center
            # transform
            angle, trans = motion_obj[b, 0, :3], motion_obj[b, 0, 3:]
            rot = Rotation.from_rotvec(angle.transpose(1, 0)).as_matrix()
            vertices = np.matmul(vertices[np.newaxis], rot.transpose(0, 2, 1)[:, np.newaxis])[:, 0] + trans.transpose(1, 0)[:, np.newaxis]
            vertices = vertices.transpose(1, 2, 0) 
            vertices_list.append(vertices)
            faces_list.append(faces)
        # return np.stack(vertices_list), np.stack(faces_list)
        return vertices_list, faces_list   #  support any batch_size


    def get_vertices(self, sample_i, frame_i):
        return self.vertices[sample_i][:, :, frame_i].squeeze().tolist()

    def get_faces(self, sample_i):
        return self.faces[sample_i][ :, :].squeeze().tolist()
    
    def get_colors(self, sample_i, frame_i):
        if self.colors is None:
            return None
        else:
            return self.colors[sample_i, ..., frame_i].tolist()

    def get_trimesh(self, sample_i, frame_i):
        return Trimesh(vertices=self.get_vertices(sample_i, frame_i),
                       faces=self.get_faces(sample_i),
                       vertex_colors=self.get_colors(sample_i, frame_i))

    def save_obj(self, save_path, sample_i, frame_i):
        mesh = self.get_trimesh(sample_i, frame_i)
        with open(save_path, 'w') as fw:
            mesh.export(fw, 'obj')
        return save_path
    
    def save_ply(self, save_path, sample_i, frame_i):
        mesh = self.get_trimesh(sample_i, frame_i)
        mesh.export(save_path)
        return save_path
    
    def save_npy(self, save_path):
        data_dict = {
            'motion': self.motions['motion_obj'][self.absl_idx, :, :, :self.real_num_frames],
            'faces': np.array(self.faces[self.absl_idx]),
            'vertices': np.array(self.vertices[self.absl_idx][:, :, :self.real_num_frames]),
            # 'contact_idx': self.contact_idxs[0, :, :self.real_num_frames],
            'contact_idx': None,
            'text': self.motions['text'][self.absl_idx],
            'length': self.real_num_frames,
        }
        np.save(save_path, data_dict)





import os
import numpy as np
import torch
# import cv2
from PIL import Image
import math
import time
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from src.utils.motion_utils.quaternion import *
from scipy.spatial.transform import Rotation
from src.utils.motion_utils.rotation_conversions import *

face_joint_indx = [2,1,17,16]
fid_l = [7,10]
fid_r = [8,11]


def recover_obj_points(obj_motion, temp_points):
    # obj_motion  [T, 3]
    angle, trans = obj_motion[:, :3].transpose(1,0), obj_motion[:, 3:].transpose(1,0)
    rot = Rotation.from_rotvec(angle.transpose(1, 0)).as_matrix()
    obj_points = np.matmul(temp_points[np.newaxis], rot.transpose(0, 2, 1)[:, np.newaxis])[:, 0] + trans.transpose(1, 0)[:, np.newaxis]

    return obj_points




def swap_left_right_position(data):
    assert len(data.shape) == 3 and data.shape[-1] == 3
    data = data.copy()
    data[..., 0] *= -1
    right_chain = [2, 5, 8, 11, 14, 17, 19, 21]
    left_chain = [1, 4, 7, 10, 13, 16, 18, 20]
    left_hand_chain = [22, 23, 24, 34, 35, 36, 25, 26, 27, 31, 32, 33, 28, 29, 30, 52, 53, 54, 55, 56]
    right_hand_chain = [43, 44, 45, 46, 47, 48, 40, 41, 42, 37, 38, 39, 49, 50, 51, 57, 58, 59, 60, 61]

    tmp = data[:, right_chain]
    data[:, right_chain] = data[:, left_chain]
    data[:, left_chain] = tmp
    if data.shape[1] > 24:
        tmp = data[:, right_hand_chain]
        data[:, right_hand_chain] = data[:, left_hand_chain]
        data[:, left_hand_chain] = tmp
    return data

def swap_left_right_rot(data):
    assert len(data.shape) == 3 and data.shape[-1] == 6
    data = data.copy()

    data[..., [1,2,4]] *= -1

    right_chain = np.array([2, 5, 8, 11, 14, 17, 19, 21])-1
    left_chain = np.array([1, 4, 7, 10, 13, 16, 18, 20])-1
    left_hand_chain = np.array([22, 23, 24, 34, 35, 36, 25, 26, 27, 31, 32, 33, 28, 29, 30,])-1
    right_hand_chain = np.array([43, 44, 45, 46, 47, 48, 40, 41, 42, 37, 38, 39, 49, 50, 51,])-1

    tmp = data[:, right_chain]
    data[:, right_chain] = data[:, left_chain]
    data[:, left_chain] = tmp
    if data.shape[1] > 24:
        tmp = data[:, right_hand_chain]
        data[:, right_hand_chain] = data[:, left_hand_chain]
        data[:, left_hand_chain] = tmp
    return data


def swap_left_right(data, n_joints):
    T = data.shape[0]
    new_data = data.copy()
    positions = new_data[..., :3*n_joints].reshape(T, n_joints, 3)
    rotations = new_data[..., 3*n_joints:].reshape(T, -1, 6)

    positions = swap_left_right_position(positions)
    rotations = swap_left_right_rot(rotations)

    new_data = np.concatenate([positions.reshape(T, -1), rotations.reshape(T, -1)], axis=-1)
    return new_data


def rigid_transform(relative, data):

    global_positions = data[..., :22 * 3].reshape(data.shape[:-1] + (22, 3))
    global_vel = data[..., 22 * 3:22 * 6].reshape(data.shape[:-1] + (22, 3))

    relative_rot = relative[0]
    relative_t = relative[1:3]
    relative_r_rot_quat = np.zeros(global_positions.shape[:-1] + (4,))
    relative_r_rot_quat[..., 0] = np.cos(relative_rot)
    relative_r_rot_quat[..., 2] = np.sin(relative_rot)
    global_positions = qrot_np(qinv_np(relative_r_rot_quat), global_positions)
    global_positions[..., [0, 2]] += relative_t
    data[..., :22 * 3] = global_positions.reshape(data.shape[:-1] + (-1,))
    global_vel = qrot_np(qinv_np(relative_r_rot_quat), global_vel)
    data[..., 22 * 3:22 * 6] = global_vel.reshape(data.shape[:-1] + (-1,))

    return data




def process_motion_np(motion, feet_thre, prev_frames, n_joints):
    # (seq_len, joints_num, 3)
    #     '''Down Sample'''
    #     positions = positions[::ds_num]

    behave_trans_matrix = np.array([[1.0, 0.0, 0.0],
                            [0.0, -1.0, 0.0],
                            [0.0, 0.0, -1.0]])

    '''Uniform Skeleton'''
    # positions = uniform_skeleton(positions, tgt_offsets)

    positions = motion[:, :n_joints*3].reshape(-1, n_joints, 3)
    rotations = motion[:, n_joints*3:]

    positions = np.einsum("mn, tjn->tjm", behave_trans_matrix, positions)

    '''Put on Floor'''
    floor_height = positions.min(axis=0).min(axis=0)[1]
    positions[:, :, 1] -= floor_height


    '''XZ at origin'''
    root_pos_init = positions[prev_frames]
    root_pose_init_xz = root_pos_init[0] * np.array([1, 0, 1])
    positions = positions - root_pose_init_xz

    '''All initially face Z+'''
    r_hip, l_hip, sdr_r, sdr_l = face_joint_indx
    across = root_pos_init[r_hip] - root_pos_init[l_hip]
    across = across / np.sqrt((across ** 2).sum(axis=-1))[..., np.newaxis]

    # forward (3,), rotate around y-axis
    forward_init = np.cross(np.array([[0, 1, 0]]), across, axis=-1)
    # forward (3,)
    forward_init = forward_init / np.sqrt((forward_init ** 2).sum(axis=-1))[..., np.newaxis]

    target = np.array([[0, 0, 1]])
    root_quat_init = qbetween_np(forward_init, target)
    root_quat_init_for_all = np.ones(positions.shape[:-1] + (4,)) * root_quat_init


    positions = qrot_np(root_quat_init_for_all, positions)

    """ Get Foot Contacts """

    def foot_detect(positions, thres):
        velfactor, heightfactor = np.array([thres, thres]), np.array([0.12, 0.05])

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


    '''Get Joint Rotation Representation'''
    rot_data = rotations

    '''Get Joint Rotation Invariant Position Represention'''
    joint_positions = positions.reshape(len(positions), -1)
    joint_vels = positions[1:] - positions[:-1]
    joint_vels = joint_vels.reshape(len(joint_vels), -1)

    data = joint_positions[:-1]
    data = np.concatenate([data, joint_vels], axis=-1)
    data = np.concatenate([data, rot_data[:-1]], axis=-1)
    data = np.concatenate([data, feet_l, feet_r], axis=-1)

    return data, root_quat_init, root_pose_init_xz[None]







def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)

COLORS = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0],
          [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255],
          [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]]

MISSING_VALUE = -1

def save_image(image_numpy, image_path):
    img_pil = Image.fromarray(image_numpy)
    img_pil.save(image_path)


def save_logfile(log_loss, save_path):
    with open(save_path, 'wt') as f:
        for k, v in log_loss.items():
            w_line = k
            for digit in v:
                w_line += ' %.3f' % digit
            f.write(w_line + '\n')


def print_current_loss(start_time, niter_state, losses, epoch=None, inner_iter=None, lr=None):

    def as_minutes(s):
        m = math.floor(s / 60)
        s -= m * 60
        return '%dm %ds' % (m, s)

    def time_since(since, percent):
        now = time.time()
        s = now - since
        es = s / percent
        rs = es - s
        return '%s (- %s)' % (as_minutes(s), as_minutes(rs))

    if epoch is not None and lr is not None :
        print('epoch: %3d niter:%6d inner_iter:%4d lr:%5f' % (epoch, niter_state, inner_iter, lr), end=" ")
    elif epoch is not None:
        print('epoch: %3d niter:%6d inner_iter:%4d' % (epoch, niter_state, inner_iter), end=" ")

    now = time.time()
    message = '%s'%(as_minutes(now - start_time))

    for k, v in losses.items():
        message += ' %s: %.4f ' % (k, v)
    print(message)


def compose_gif_img_list(img_list, fp_out, duration):
    img, *imgs = [Image.fromarray(np.array(image)) for image in img_list]
    img.save(fp=fp_out, format='GIF', append_images=imgs, optimize=False,
             save_all=True, loop=0, duration=duration)


def save_images(visuals, image_path):
    if not os.path.exists(image_path):
        os.makedirs(image_path)

    for i, (label, img_numpy) in enumerate(visuals.items()):
        img_name = '%d_%s.jpg' % (i, label)
        save_path = os.path.join(image_path, img_name)
        save_image(img_numpy, save_path)


def save_images_test(visuals, image_path, from_name, to_name):
    if not os.path.exists(image_path):
        os.makedirs(image_path)

    for i, (label, img_numpy) in enumerate(visuals.items()):
        img_name = "%s_%s_%s" % (from_name, to_name, label)
        save_path = os.path.join(image_path, img_name)
        save_image(img_numpy, save_path)


def compose_and_save_img(img_list, save_dir, img_name, col=4, row=1, img_size=(256, 200)):
    # print(col, row)
    compose_img = compose_image(img_list, col, row, img_size)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    img_path = os.path.join(save_dir, img_name)
    # print(img_path)
    compose_img.save(img_path)


def compose_image(img_list, col, row, img_size):
    to_image = Image.new('RGB', (col * img_size[0], row * img_size[1]))
    for y in range(0, row):
        for x in range(0, col):
            from_img = Image.fromarray(img_list[y * col + x])
            # print((x * img_size[0], y*img_size[1],
            #                           (x + 1) * img_size[0], (y + 1) * img_size[1]))
            paste_area = (x * img_size[0], y*img_size[1],
                                      (x + 1) * img_size[0], (y + 1) * img_size[1])
            to_image.paste(from_img, paste_area)
            # to_image[y*img_size[1]:(y + 1) * img_size[1], x * img_size[0] :(x + 1) * img_size[0]] = from_img
    return to_image


def list_cut_average(ll, intervals):
    if intervals == 1:
        return ll

    bins = math.ceil(len(ll) * 1.0 / intervals)
    ll_new = []
    for i in range(bins):
        l_low = intervals * i
        l_high = l_low + intervals
        l_high = l_high if l_high < len(ll) else len(ll)
        ll_new.append(np.mean(ll[l_low:l_high]))
    return ll_new


def motion_temporal_filter(motion, sigma=1):
    motion = motion.reshape(motion.shape[0], -1)
    # print(motion.shape)
    for i in range(motion.shape[1]):
        motion[:, i] = gaussian_filter(motion[:, i], sigma=sigma, mode="nearest")
    return motion.reshape(motion.shape[0], -1, 3)

