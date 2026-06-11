import torch 
from torch import nn, Tensor
import torch.nn.functional as F


class MPJPE(nn.Module):
    def __init__(self,
                 dataset:str='humanml') -> None:
        super().__init__()
        self.joint_num = 22 if dataset == 'humanml' else 21
        self.mse_loss = nn.MSELoss()
        
        
    def calc_fn(self, m1, m2):
        return calc_mpjpe(preds=m1, target=m2)
        
    def forward(self, 
                motion_inp: Tensor, 
                motion_ref: Tensor,
                length: Tensor = None):
        """
        Args:
            motion_inp (Tensor): [B, L, J, 3]
            motion_ref (Tensor): [B, L, E]
            length (Tensor, optional): E. Defaults to None, if None no mask
        """
        assert motion_inp.shape == motion_ref.shape
        
        if len(motion_inp.shape) < 3:
            motion_ref = motion_inp.unsqueeze(0)
            motion_ref = motion_ref.unsqueeze(0)    
            
            return self.calc_fn(motion_inp, motion_ref)
                
        B, L, J, _ = motion_inp.shape
        assert self.joint_num == J
        
        motion_mask = (motion_inp.reshape(B*L, -1)!=0).any(dim=-1) # True for use
        motion_inp = motion_inp.reshape(B*L*J, -1)[motion_mask]
        motion_ref = motion_ref.reshape(B*L*J, -1)[motion_mask]
            
        return torch.norm(motion_inp-motion_ref, p="fro", dim=-1).mean()
    
    def get_length_mask(self, length:Tensor):
        pass
        
        

class PAMPJPE(MPJPE):
    def __init__(self, 
                 dataset: str = 'humanml',
                 root_id: int = 0) -> None:
        super().__init__(dataset)
        self.root_id = root_id
        
    def calc_fn(self, m1, m2):
        return calc_pampjpe(m1, m2)      
    def forward(self, motion_inp: Tensor, 
                motion_ref: Tensor, 
                length: Tensor = None):
        return super().forward(motion_inp, motion_ref, length, type)
    
    



import torch


def batch_compute_similarity_transform_torch(S1, S2):
    '''
    Computes a similarity transform (sR, t) that takes
    a set of 3D points S1 (3 x N) closest to a set of 3D points S2,
    where R is an 3x3 rotation matrix, t 3x1 translation, s scale.
    i.e. solves the orthogonal Procrutes problem.
    '''
    transposed = False
    if S1.shape[0] != 3 and S1.shape[0] != 2:
        S1 = S1.permute(0,2,1)
        S2 = S2.permute(0,2,1)
        transposed = True
    assert(S2.shape[1] == S1.shape[1])

    # 1. Remove mean.
    mu1 = S1.mean(axis=-1, keepdims=True)
    mu2 = S2.mean(axis=-1, keepdims=True)

    X1 = S1 - mu1
    X2 = S2 - mu2

    # 2. Compute variance of X1 used for scale.
    var1 = torch.sum(X1**2, dim=1).sum(dim=1)

    # 3. The outer product of X1 and X2.
    K = X1.bmm(X2.permute(0,2,1))

    # 4. Solution that Maximizes trace(R'K) is R=U*V', where U, V are
    # singular vectors of K.
    U, s, V = torch.svd(K)

    # Construct Z that fixes the orientation of R to get det(R)=1.
    Z = torch.eye(U.shape[1], device=S1.device).unsqueeze(0)
    Z = Z.repeat(U.shape[0],1,1)
    Z[:,-1, -1] *= torch.sign(torch.det(U.bmm(V.permute(0,2,1))))

    # Construct R.
    R = V.bmm(Z.bmm(U.permute(0,2,1)))

    # 5. Recover scale.
    scale = torch.cat([torch.trace(x).unsqueeze(0) for x in R.bmm(K)]) / var1

    # 6. Recover translation.
    t = mu2 - (scale.unsqueeze(-1).unsqueeze(-1) * (R.bmm(mu1)))

    # 7. Error:
    S1_hat = scale.unsqueeze(-1).unsqueeze(-1) * R.bmm(S1) + t

    if transposed:
        S1_hat = S1_hat.permute(0,2,1)

    return S1_hat, (scale, R, t)


def compute_mpjpe(preds, target, valid_mask=None, pck_joints=None, sample_wise=False):
    """
    Mean per-joint position error (i.e. mean Euclidean distance)
    often referred to as "Protocol #1" in many papers.
    """
    assert preds.shape == target.shape, print(preds.shape, target.shape)    # BxJx3
    mpjpe = torch.norm(preds - target, p=2, dim=-1) # BxJ
    
    if pck_joints is None:
        if sample_wise:
            mpjpe_batch = (mpjpe*valid_mask.float()).sum(-1)/valid_mask.float().sum(-1) if valid_mask is not None else mpjpe.mean(-1)
        else:
            mpjpe_batch = mpjpe[valid_mask] if valid_mask is not None else mpjpe
        return mpjpe_batch
    else:
        mpjpe_pck_batch = mpjpe[:,pck_joints]
        return mpjpe_pck_batch


def align_by_parts(joints, align_inds=None):
    if align_inds is None:
        return joints
    pelvis = joints[:, align_inds].mean(1)
    return joints - torch.unsqueeze(pelvis, dim=1)


def calc_mpjpe(preds, target, align_inds=[0], sample_wise=False, trans=None):
    # Expects BxJx3
    valid_mask = None
    if align_inds is not None:
        preds_aligned = align_by_parts(preds, align_inds=align_inds)
        if trans is not None:
            preds_aligned += trans
        target_aligned = align_by_parts(target, align_inds=align_inds)
    else:
        preds_aligned, target_aligned = preds, target
    mpjpe_each = compute_mpjpe(preds_aligned, target_aligned, valid_mask=valid_mask, sample_wise=sample_wise)
    return mpjpe_each*1000


def calc_pampjpe(preds, target, sample_wise=False, return_transform_mat=False):
    # Expects BxJx3
    target, preds = target.float(), preds.float()
    # extracting the keypoints that all samples have valid annotations
    # valid_mask = (target[:, :, 0] != -2.).sum(0) == len(target)
    preds_tranformed, PA_transform = batch_compute_similarity_transform_torch(preds, target)
    pa_mpjpe_each = compute_mpjpe(preds_tranformed, target, sample_wise=sample_wise)
    if return_transform_mat:
        return pa_mpjpe_each, PA_transform
    else:
        return pa_mpjpe_each*1000
    