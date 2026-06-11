import torch
import os
from train.utils.checkpoint import CheckPoint


class Trainer(object):
    def __init__(self, cfg) -> None:
        """ Trainer class for deep learning based traning.
        Args:
            cfg: any config like class.  
        """
        self.cfg = cfg
        
        self.nepoch = cfg.TRAIN.nepoch
        self.init_lr = cfg.TRAIN.init_lr
        self.train_bs = cfg.TRAIN.train_bs
        self.valid_bs = cfg.TRAIN.valid_bs
        
        self.is_load_history = cfg.TRAIN.is_load_history
        
        self.checkpoint = CheckPoint(cfg=cfg)
        
        self.valid_start = cfg.TRAIN.valid_start
        self.valid_step = cfg.TRAIN.valid_step
        
    def fit(self):
        pass
    
    def _set_lr_scheduler(self, lr_scheduler):
        self.lr_scheduler = lr_scheduler
    
    
    
    def _load_history(self):
        pass