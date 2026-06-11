import bpy # type: ignore

import mathutils # type: ignore
from mathutils import Matrix, Vector # type: ignore
import argparse

import numpy as np

import sys
import os

# parser = argparse.ArgumentParser(description='parameter for animation options')
# parser.add_argument('smpl_path', type=str, help='input npz file path')
# parser.add_argument('output_path', type=str, help='output mp4 file path')
# parser.add_argument('body_color', type=tuple, help='tuple of 4 for body color', 
#                    default=(0.8003, 0.106627, 0.565328, 1))
# parser.add_argument('floor_color', type=tuple, help='floor color', 
#                    default=(0.5, 0.5, 0.5, 1))

# args = parser.parse_args()
args = sys.argv[-1]

# print(args, '====================')

smpl_path = args

# smpl_path = '/home/zen/phd/zhoi/omomo_missed/sub1_mop_001.npz'

seq_name = smpl_path[smpl_path.rfind('/')+1:-4]
print('seq_name', seq_name)

obj_name = seq_name[seq_name.find('_') + 1: seq_name.rfind('_')] + '_cleaned_simplified'


output_path = os.path.join('/home/zen/phd/zhoi/output/omomo_output', seq_name + '.mp4')

obj_dir = "/media/zen/Data/omomo/data/captured_objects/"



obj_file_path = smpl_path

bpy.data.objects['Cube'].select_set(True)
bpy.ops.object.delete()
bpy.context.scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.4, 0.4, 0.4, 1)     

# Add npz file for human motionanimation. 
bpy.ops.object.smplx_add_animation(filepath=smpl_path)

# Change Color
bpy.data.materials[-1].node_tree.nodes["Principled BSDF"].inputs[0].default_value = (0.8003, 0.106627, 0.565328, 1)
bpy.ops.object.smplx_snap_ground_plane() # snap to ground
# z_min = ground_result[-1]


# load obj file for objects
bpy.ops.wm.obj_import(filepath=obj_dir + obj_name + '.obj', 
directory=obj_dir, 
files=[{"name":obj_name + '.obj', "name":obj_name + '.obj'}])


obj = bpy.data.objects[obj_name]

obj_data = np.load(obj_file_path, allow_pickle = True)

rotation_matrices = obj_data['angles']
scale = obj_data['scale']
trans = obj_data['otrans']

obj.rotation_mode = 'XYZ'
for i, rotation_matrix in enumerate(rotation_matrices):
    blender_matrix = Matrix(rotation_matrix)
    
    quaternion = blender_matrix.to_quaternion()
    euler_angles = quaternion.to_euler()
    
    bpy.context.scene.frame_set(i + 1)
    obj.rotation_euler = euler_angles
    obj.keyframe_insert(data_path='rotation_euler')
    
    s = scale[i]
    obj.scale = (s, s, s)
    obj.keyframe_insert(data_path='scale')
    
    tran = trans[i]
    obj.location = tran
    obj.keyframe_insert(data_path='location')



offset = np.load(smpl_path, allow_pickle=True)['trans'][0,[0,1]].tolist()
print('======================== offset is========================', offset)
camera_offset = (offset[0], offset[1], 0)
bpy.data.objects['Camera'].location += Vector(camera_offset)



# Add a plane mesh
bpy.ops.mesh.primitive_plane_add(size=5)  # Adjust the size as needed
# Get the newly added plane object
plane_obj = bpy.context.object
# Create a new material
mat = bpy.data.materials.new(name="GdataroundMaterial")

# Assign a color to the material (you can also use textures, shaders, etc.)
mat.diffuse_color = (0.1, 0.1, 0.1, 1)  # Gray color (RGB)

# Assign the material to the plane object
if plane_obj.data.materials:
    # Assign the material to the first slot
    plane_obj.data.materials[0] = mat
else:
    # There are no materials assigned, so add the material to the object
    plane_obj.data.materials.append(mat)

# Move the plane to the desired position (optional)
plane_obj.location = (offset[0], offset[1], 0)  # Adjust the Z-coordinate to position the plane above or below the ground


bpy.context.scene.render.image_settings.file_format = 'FFMPEG'
bpy.context.scene.render.ffmpeg.format = 'MPEG4'
bpy.context.scene.render.ffmpeg.codec = 'H264'

# Set output directory and filename

output_dir = os.path.dirname(output_path)
print(output_dir)

os.makedirs(output_dir, exist_ok=True)

bpy.context.scene.render.filepath = f"{output_path}"
# Set start and end frames for the animation
bpy.context.scene.frame_start = 1
bpy.context.scene.frame_end = len(trans) # Adjust frame range as needed
# Render animation
bpy.ops.render.render(animation=True)
    
bpy.ops.wm.quit_blender()