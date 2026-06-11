import torch

from torch import Tensor
from src.utils.motion_utils.body_model import BodyModel
from src.utils.motion_utils.param_utils import hand_relax_pose
from src.utils.motion_utils.j2s.joints2smpl import joints2smpl
from src.utils.motion_utils.rotation_conversions import rotation_6d_to_axis_angle

class PoseConverter(object):
    """ convert between different kind of pose. Th
currently support 
        1. amass to joint xyz
        2. joint to amass
    """
    def __init__(self,
                 bm_fname: str = 'deps/body_models/smplh/neutral/model.npz',
                 smpl_type: str = 'body_only',
                 device: str = 'cuda'
                 ) -> None:
        self.bm_fname = bm_fname
        self.bm = BodyModel(bm_fname=bm_fname)
        self.smpl_type = smpl_type
        self.device = device
        
        self.hand_relax_pose = Tensor(hand_relax_pose) # [90, ]
        
        
    def joint2smpl(self, joint: Tensor):
        """
        Args:
            joint (Tensor): [B, J, 3], J could be either 22, 24, or 
            batch_size (Tensor, optional): _description_. Defaults to None.
        """
        
        batch_size = joint.shape[0]

        j2s = joints2smpl(num_frames=batch_size,device_id=0,
                          cuda=self.device=='cuda')
        
        trans = joint[:,0,:]
        pose_6d = j2s.joint2smpl(joint)
        pose_aa = rotation_6d_to_axis_angle(pose_6d)
        return {'trans': trans, 'pose': pose_aa}
    
    def smpl2joint(self, pose: Tensor, trans: Tensor, 
                   beta: Tensor=None, pose_hand: Tensor=None,
                   jaw_eyes_place:bool=False):
        """
        Args:
            pose (Tensor): [B, 22*3] including root orient
            trans (Tensor): [B, 3]
            beta (Tensor, optional): [10] or [16]. Defaults to None.
            pose_hand (Tensor, optional): [30]. Defaults to None.
            jaw_eyes_place: False
        
        Returns:
            joint of 52 [B, 52, 3] if not jaw_eyes_place else [B,55,3]
        """
        B = pose.shape[0]
        
        if pose_hand is None:
            pose_hand = self.hand_relax_pose.unsqueeze(0).expand(B, -1)
        
        if jaw_eyes_place:
            assert 'smplx' in self.bm.__class__.__name__
            jaw_eyes_pose = torch.zeros(B, 3*3).to(pose.device)
            return 
        else:
            return
    
