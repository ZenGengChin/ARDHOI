import torch

from typing import List
import joblib
import numpy as np
from torch.utils.data import DataLoader, Dataset

class motion_collection_dataset(Dataset):
    """ A wrapper for different motion dataset. 
        Each dataset should has the following form:
        for __get_item__(idx):
        a dictionary of "motion": motion : [T, ...]
                     of "length": length : int
                     of "text": a string.  "maybe not"
    """
    def __init__(self, dataset_list:List[Dataset], normed = False) -> None:
        super().__init__()
        self.dataset_list = dataset_list
        self.len_list = [len(dataset) for dataset in dataset_list]
        

        self.normed = normed
        
        self.mean_std_file = 'dataset/omomo/omomo_mean_max_mena_std_file_axis_angle.p' if normed \
            else 'dataset/omomo/omomo_mean_max_mena_std_file_axis_angle_denormed.p'
        self.mean_std = joblib.load(self.mean_std_file)

        self.mean_std['motion'] = {
            'mean': np.concatenate([
                self.mean_std['trans']['mean'],
                self.mean_std['root_orient']['mean'] if self.normed else np.zeros([3,]),
                self.mean_std['pose_body']['mean'] if self.normed else np.zeros([3 * 21,])
            ], axis=-1),
            'std': np.concatenate([
                self.mean_std['trans']['std'],
                self.mean_std['root_orient']['std'] if self.normed else np.ones([3,]),
                self.mean_std['pose_body']['std'] if self.normed else np.ones([3*21,])
            ], axis=-1)
        }
    
    def get_index(self, index):
        past_len = 0
        for i, length in enumerate(self.len_list):
            if index >= past_len + length:
                past_len += length
            else:
                return i, index - past_len
            
            
    def __getitem__(self, index):
        dataset_idx, data_idx = self.get_index(index=index)
        return self.dataset_list[dataset_idx][data_idx]


    def denorm(self, data):
        """
        Args:
            data: dict contains at least 'motion'
        Returns:
            data: dict contains motion
        """
        data['motion'] = data['motion'] * self.mean_std['motion']['std'] + self.mean_std['motion']['mean']
        return data
    

    def denorm_key(self, data:torch.Tensor, key:str):
        """
        Args:
            data (torch.tensor or numpy): [(B), L, 3]
            key: str
        Returns:
            data: (torch.tensor or numpy): [(B), L, 3]
        """
        data = (data * self.mean_std[key]['std'].reshape(-1,)) + self.mean_std[key]['mean'].reshape(-1,)
        return data

    
    def __len__(self):
        return sum(self.len_list)
    
    
def collate_helper(b:dict):
    if 'motion' not in b.keys():
        return torch.cat([
            torch.tensor(b['trans']), 
            torch.tensor(b['root_orient']), 
            torch.tensor(b['pose_body'])], dim=-1)
    else:
        return torch.tensor(b['motion'])
    

def motion_collate_fn(batch):
    """ This is a motion only collate function, only length and motion.

    Args:
        batch (list): list of data, each is a dictionary
    """
    
    motion = torch.stack([collate_helper(b) for b in batch]).float()
    length = torch.tensor([b['length'] for b in batch]).long()
    
    return {'motion': motion, 'length':length}