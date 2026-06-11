import bpy  # type: ignore
import os
import argparse
import numpy as np
from mathutils import Vector, Quaternion # type: ignore
from math import radians

def blender_animate(smpl_path: str,
                    obj_motion_path: str,
                    obj_mesh_path,
                    output_path: str,
                    body_color: tuple = (0.78, 0.557, 0, 1),
                    floor_color: tuple = (0.1, 0.1, 0.1, 1)):
    # Delete the initial cube.
    bpy.data.objects['Cube'].select_set(True)
    bpy.ops.object.delete()
    bpy.context.scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.4, 0.4, 0.4, 1)  # Set RGB values and alpha

    obj_dir = os.path.dirname(obj_mesh_path)
    obj_filename = os.path.basename(obj_mesh_path)
    bpy.ops.wm.obj_import(filepath=os.path.join(obj_dir, obj_filename), 
                          directory=obj_dir,  
                          files=[{"name":obj_filename, "name":obj_filename}])
    
    bpy.ops.object.origin_set(type='GEOMETRY_ORIGIN', center='MEDIAN')
    
    
    obj_motion_data = np.load(obj_motion_path, allow_pickle = True)
    translations = obj_motion_data['trans']
    angles = obj_motion_data['angles']
    
    trans_quaternion = Quaternion((1,0,0),radians(-90)) # for rotation 90
    
    obj = bpy.data.objects[obj_filename[:-4]] # remove .obj
    
    
    # Add npz file for animation. 
    bpy.ops.object.smplx_add_animation(filepath=smpl_path)
    
    # Change Color
    bpy.data.materials[-1].node_tree.nodes["Principled BSDF"].inputs[0].default_value = body_color
    bpy.ops.object.smplx_snap_ground_plane() # snap to ground
    # z_min = ground_result[-1]
    
    for frame, translation in enumerate(translations[:len(angles)], start=0):
        bpy.context.scene.frame_set(frame)
        x,y,z = translation[0], translation[1], translation[2]
        obj.location = (x,z,-y-bpy.context.active_object['min_z_value']+0.05)
        
        rod = Vector((angles[frame, 0], angles[frame, 1], angles[frame,2]))
        angle_rad = rod.length
        axis = rod.normalized()

        if obj.rotation_mode != 'QUATERNION':
            obj.rotation_mode = 'QUATERNION'

        quat = Quaternion(axis, angle_rad)
        quat = trans_quaternion @ quat
        
        obj.rotation_quaternion = quat
        obj.keyframe_insert(data_path="rotation_quaternion", index=-1)
        
        # obj.location = translation
        obj.keyframe_insert(data_path="location", index=-1) 
    


    offset = np.load(smpl_path, allow_pickle=True)['trans'][0,[0,2]].tolist()
    camera_offset = (offset[0], offset[1], 0)
    bpy.data.objects['Camera'].location += Vector(camera_offset)
    
    # Add a plane mesh
    bpy.ops.mesh.primitive_plane_add(size=5)  # Adjust the size as needed
    # Get the newly added plane object
    plane_obj = bpy.context.object
    # Create a new material
    mat = bpy.data.materials.new(name="GdataroundMaterial")

    # Assign a color to the material (you can also use textures, shaders, etc.)
    mat.diffuse_color = floor_color  # Gray color (RGB)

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
    bpy.context.scene.frame_end = 300 # Adjust frame range as needed
    # Render animation
    bpy.ops.render.render(animation=True)
        
    bpy.ops.wm.quit_blender()



import sys
    
if __name__ == '__main__':
    # parser = argparse.ArgumentParser(description='parameter for animation options')
    # parser.add_argument('smpl_path', type=str, help='input npz file path')
    # parser.add_argument('output_path', type=int, help='output mp4 file path')
    # parser.add_argument('body_color', type=tuple, help='tuple of 4 for body color', 
    #                     default=(0.8003, 0.106627, 0.565328, 1))
    # parser.add_argument('floor_color', type=tuple, help='floor color', 
    #                     default=(0.5, 0.5, 0.5, 1))
    
    # args = parser.parse_args()
    
    
    # script_name = sys.argv[0]
    # args = sys.argv[5:]
    
    # blender_animate(
    #     smpl_path=args[0],
    #     output_path=args[1],
    # )
    
    blender_animate(
        smpl_path='/home/zen/phd/zhoi/amass_box.npz',
        obj_motion_path='/media/zen/Data/raw_behave/Date01_Sub01_boxlarge_hand/object_fit_all.npz',
        obj_mesh_path='/home/zen/phd/zhoi/dataset/behave_t2m/object_mesh/boxlarge/boxlarge.obj',
        output_path='output/boxlarge.mp4'
    )
    
    # blender_animate(
    #     smpl_path='/home/zen/phd/zhoi/amass_back.npz',
    #     obj_motion_path='dataset/raw_behave/Date01_Sub01_backpack_back/object_fit_all.npz',
    #     obj_mesh_path='dataset/behave_t2m/object_mesh/backpack/backpack.obj',
    #     output_path='output/backpack.mp4'
    # )