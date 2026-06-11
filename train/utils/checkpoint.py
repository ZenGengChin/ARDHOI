import torch
import os


class CheckPoint(object):
    def __init__(self, cfg, path=None) -> None:
        self.path = path
        self.cfg = cfg
        self.checkpoint_dict = torch.load(self.path)
        self.is_load_history = cfg.is_load_history
        
        self.ckpt_dict = {
            'cfg': self.cfg,
            'history': self.checkpoint_dict,
            'model': torch.load()
        }

    def load(self, cfg, path=None):
        self.cfg = cfg
        self.path = path

    def save(self, checkpoints_dict:dict=None, save_path:str=None):
        """ Save the result in a folder, containing:
            1. cfg file.
            2. log file and history if needed.
                (1) Traning and Validation loss.
                (2) Evaluatoins for both traning and validation.
                (3) Learning rate and batch_size.
            3. 
        Args:
            checkpoints_dict:
            save_path (str): path in the  Defaults to None.

        Raises:
            TypeError: if the save_path is not valid.
        """
        if save_path is None:
            try:
                save_path = os.path.join('log', self.path.NAME)
            except:
                raise FileNotFoundError
        
        if os.path.exists(save_path) and (not self.is_resume):
            raise TypeError
        
        if not os.path.exists(save_path):
            os.mkdir(save_path)
            torch.save(checkpoints_dict if checkpoints_dict else self.ckpt_dict)
            
            
            
''' CheckPoint Protocl Base 1
    1. folder with experiments name
    2. subfolder is the time for different time step. 
'''
            
''' Log Protocol Base 2

- Loss
    - Train Loss
        - total loss
        - *
    - Test/Eval Loss

- Metric
    - Train Metric (optional)
    - Eval / Test Metric
'''
        