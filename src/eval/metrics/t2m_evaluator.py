import os

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.eval.metrics.t2m_metrics import HOIT2MMetrics


class HOIT2MEvaluator:
    def __init__(self, 
                 cfg:DictConfig, 
                 eval_dataset: Dataset,
                 collate_fn,
                 model:torch.nn.Module=None
                 ) -> None:
        """
        Args:
            cfg (DictConfig):
            eval_dataset (Dataset): eval dataest is mdm dataset of evalmode
            model (torch.nn.Module): model should have 
                forward(motions:, text:, lengths:)
        """
        self.cfg = cfg
        self.eval_dataset = eval_dataset
        self.collate_fn = collate_fn
        self.model = model
        
        if eval_dataset is not None:
            self.eval_loader = DataLoader(
                dataset=self.eval_dataset,
                batch_size=32,  # can not be changed due to R-precision
                drop_last=True,
                shuffle=True,
                collate_fn=collate_fn
            )
        
        self.get_t2m_evaluator()
        self.configure_metrics()
    
    def evaluate(self):
        for batch in tqdm(self.eval_loader):
            rst = self.t2m_eval(batch=batch)
            self.TM2TMetrics.update(text_embeddings=rst['lat_t'],
                                    recmotion_embeddings=rst['lat_rm'],
                                    gtmotion_embeddings=rst['lat_m'],
                                    lengths=batch['length'].numpy().tolist())
        
        return self.TM2TMetrics.compute()
        
    
    def get_t2m_evaluator(self):
        """
        load T2M text encoder and motion encoder for evaluating
        """
        
        if not self.eval_dataset:
            return
        from src.eval.model.movement_encoder import MovementAutoEncoderLit
        from src.eval.model.text_motion_encoder import MotionTextContrastiveLit
        
        self.t2m_moveencoder = MovementAutoEncoderLit.load_from_checkpoint(
            checkpoint_path=os.path.join('./ckpt', self.cfg.movementencoder.name, 'best.ckpt'),
            cfg = self.cfg, map_location='cpu'
        ).encoder
        
        self.motion_text_model = MotionTextContrastiveLit.load_from_checkpoint(
            checkpoint_path=os.path.join('./ckpt', self.cfg.motiontextmatch.name, 'best.ckpt'),
            cfg = self.cfg, movement_encoder=self.t2m_moveencoder, map_location='cpu'
        )
                
        self.t2m_textencoder = self.motion_text_model.text_encoder
        self.t2m_motionencoder = self.motion_text_model.motion_encoder

        
        # freeze params
        self.t2m_textencoder.eval()
        self.t2m_moveencoder.eval()
        self.t2m_motionencoder.eval()
        for p in self.t2m_textencoder.parameters():
            p.requires_grad = False
        for p in self.t2m_moveencoder.parameters():
            p.requires_grad = False
        for p in self.t2m_motionencoder.parameters():
            p.requires_grad = False
            
    def configure_metrics(self):
        self.TM2TMetrics = HOIT2MMetrics(diversity_times=30)

    def load_model(self, movement_encoder, motion_encoder, text_encoder):
        self.t2m_moveencoder = movement_encoder
        self.t2m_motionencoder = motion_encoder
        self.t2m_textencoder = text_encoder

    def t2m_eval(self, batch, motion_gen=None):
        texts = batch['text']
        motions = batch["motion"].detach().clone()
        lengths = batch["length"]
        word_embs = batch["word_embedding"].detach().clone()
        pos_ohot = batch["pos_one_hot"].detach().clone()
        text_lengths = batch["sent_len"].detach().clone()
    

        if motion_gen is not None:
            feats_rst = motion_gen
        else:
            feats_rst = motions
            
        # renorm for t2m evaluators
        # feats_rst = torch.Tensor(renorm(feats_rst.cpu().detach().numpy()))
        # motions = torch.Tensor(renorm(motions.cpu().detach().numpy()))

        # t2m motion encoder
        m_lens = lengths.clone()
        m_lens = m_lens.clone().detach().to(motions.device)
        align_idx = np.argsort(m_lens.data.tolist())[::-1].copy()
        motions = motions[align_idx] if self.cfg.movementencoder.is_shape else motions[align_idx,:,:self.cfg.movementencoder.dim_pose]
        if motion_gen is None:
            feats_rst = feats_rst[align_idx] if self.cfg.movementencoder.is_shape else feats_rst[align_idx,:,:self.cfg.movementencoder.dim_pose]
        else:
            feats_rst = feats_rst[align_idx]
        m_lens = m_lens[align_idx]
        m_lens = torch.div(m_lens, 4, rounding_mode="floor")

        recons_mov = self.t2m_moveencoder(feats_rst).detach()
        recons_emb = self.t2m_motionencoder(recons_mov, m_lens)
        motion_mov = self.t2m_moveencoder(motions).detach()
        motion_emb = self.t2m_motionencoder(motion_mov, m_lens)

        # t2m text encoder
        text_emb = self.t2m_textencoder(word_embs, pos_ohot,
                                        text_lengths)[align_idx]

        rs_set = {
            "m_ref": motions,
            "m_rst": feats_rst,
            "lat_t": text_emb,
            "lat_m": motion_emb,
            "lat_rm": recons_emb
        }
        return rs_set
