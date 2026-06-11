from src.utils.motion_utils.body_model import BodyModel
from src.utils.motion_utils.rotation_conversions import axis_angle_to_matrix
from torch import Tensor
import torch
import pyrender
import open3d
from src.utils.motion_utils.param_utils import relax_hand_pose
import trimesh
import os
from tqdm import tqdm
import numpy as np

class ObjFileGenerator(object):
    def __init__(self, bm_fname = 'deps/body_models/smplx/'+'neutral'+'/model.npz'
                 ) -> None:
        
        self.bm = BodyModel(bm_fname= bm_fname, num_betas=16)
        
        
        
        
    def generate(
        self,
        motion: Tensor,
        object_obj_path: str,
        output_folder: str):
        
        if not os.path.exists(output_folder):
            os.makedirs(output_folder, exist_ok=True)
                
        L, E = motion.shape
        
        pose_hand = torch.tensor(relax_hand_pose).unsqueeze(0).expand(L, -1) # L, 30
        
        smpl = self.bm.forward(
            root_orient=(motion[:,3:6]).float(),
            pose_body=(motion[:,6:69]).float(),
            trans=(motion[:,:3]).float(),
            pose_hand=pose_hand[:].float()
        )

        smpl_vertices = smpl.v
    
        axis_angle = motion[:, 72:].detach().cpu()
        rotation_matrices = axis_angle_to_matrix(axis_angle).numpy() # 240, 3, 3

        for i in tqdm(range(L)):
            verts = smpl_vertices[i]
            verts = verts.detach().cpu().numpy()
            smpl_mesh = trimesh.base.Trimesh(verts, self.bm.f.detach().cpu().numpy())

            with open(os.path.join(output_folder, 'smpl' + str(i) + '.obj'), 'w') as fp:
                smpl_mesh.export(fp, 'obj')
                
            obj_mesh = trimesh.load(object_obj_path)

            obj_translation = motion[i, 69:72].detach().cpu().numpy() # 3
            translation_matrix = np.eye(4)
            translation_matrix[:3, 3] = obj_translation
            rotation_matrix = np.eye(4)
            rotation_matrix[:3,:3] = rotation_matrices[i]
            
            transformation_matrix = np.dot(translation_matrix, rotation_matrix)
            
            transformed_mesh = obj_mesh.copy()
            transformed_mesh.apply_transform(transformation_matrix)
            
            with open(os.path.join(output_folder, 'obj' + str(i) + '.obj'), 'w') as fp:
                transformed_mesh.export(fp, 'obj')

            # Rotation (axis-angle)


            

            
            

        
        