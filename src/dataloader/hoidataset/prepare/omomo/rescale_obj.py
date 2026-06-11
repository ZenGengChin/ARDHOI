import joblib


import torch

import joblib

import os
import trimesh


dataset = joblib.load('dataset/omomo/train_diffusion_manip_seq_joints24.p')


obj_scale_dict = {}

for data in dataset.values():
    # print(data['seq_name'])
    # scale = data['obj_scale']
    # print(scale)
    obj_name = data['seq_name'].split('_')[1]
    if obj_name in obj_scale_dict.keys():
        continue
    
    else:
        obj_scale = sum(data['obj_scale']) / len(data['obj_scale'])
        obj_scale_dict.update({obj_name:obj_scale})
    
captured_obj_dir = 'dataset/omomo/captured_objects'
rescaled_obj_dir = 'dataset/omomo/rescaled_objects'

os.makedirs(rescaled_obj_dir, exist_ok=True)

for obj_name in obj_scale_dict.keys():
    obj_file_name = os.path.join(captured_obj_dir, obj_name + '_cleaned_simplified.obj')
    mesh = trimesh.load(obj_file_name)
    scale_factor = obj_scale_dict[obj_name]
    
    mesh.vertices *= scale_factor
    
    mesh.export(os.path.join(os.path.join(rescaled_obj_dir, obj_name + '.obj')))

    
    