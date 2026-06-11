import math
import time
from typing import List

import clip
import lightning as L
import numpy as np
import torch
import torch.nn as nn
from src.eval.model.movement_encoder import MovementAutoEncoderLit
import torch.nn.functional as F
from omegaconf import OmegaConf
from src.utils.data_utils.word_vectorizer import POS_enumerator

from src.eval.metrics.t2m_metrics import HOIT2MMetrics

class TextEncoderTHOR(nn.Module):
    def __init__(self, dim_hidden) -> None:
        super().__init__()
        self.clip_model, _ = clip.load("ViT-B/32", jit=False)
        self.text_proj = nn.Linear(dim_hidden, dim_hidden)
                    
    def forward(self, text:List)->torch.Tensor:
        tokens = clip.tokenize(texts=text, truncate=True).cuda()
        text_feature = self.clip_model.encode_text(tokens).float()
        text_feature = self.text_proj(text_feature)
        return text_feature
    

class ContrastiveLoss(torch.nn.Module):
    """
    Contrastive loss function.
    Based on: http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
    """
    def __init__(self, margin=10.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2, keepdim=True)
        loss_contrastive = torch.mean((1-label) * torch.pow(euclidean_distance, 2) +
                                      (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))
        return loss_contrastive


import torch.nn.functional as F

def nt_xent_loss(z_i, z_j, temperature=0.5):
    """
    Compute the NT-Xent loss.
    
    Parameters:
    - z_i: Tensor of shape [batch_size, embedding_dim]
    - z_j: Tensor of shape [batch_size, embedding_dim]
    - temperature: Temperature parameter for scaling similarities
    
    Returns:
    - loss: NT-Xent loss
    """
    batch_size = z_i.size(0)
    
    # Normalize the embeddings to unit vectors
    z_i = F.normalize(z_i, dim=1)
    z_j = F.normalize(z_j, dim=1)
    
    # Compute similarity matrix
    similarity_matrix = torch.matmul(z_i, z_j.T) / temperature
    
    # Labels for positive pairs
    labels = torch.arange(batch_size).to(z_i.device)
    
    # Compute loss
    loss_i = F.cross_entropy(similarity_matrix, labels)
    loss_j = F.cross_entropy(similarity_matrix.T, labels)
    
    loss = (loss_i + loss_j) / 2
    return loss

        
class MotionEncoderTHOR(nn.Module):
    def __init__(self,
                 d_model=512,
                 nhead=4,
                 nlayer=8,
                 dim_hidden=1024,
                 dropout=0.1) -> None:
        super().__init__()
        trm_encoder_layer = nn.TransformerEncoderLayer(
            d_model = d_model,
            nhead=nhead,
            batch_first=True,
            dim_feedforward=dim_hidden,
            dropout=dropout
        )
        self.motion_token = nn.Parameter(torch.randn(d_model))
        self.trm_encoder = nn.TransformerEncoder(encoder_layer=trm_encoder_layer,
                                                 num_layers=nlayer)
        
    def forward(self, movement:torch.Tensor, mask:torch.Tensor=None)->torch.Tensor:
        if mask is not None:
            mask = torch.cat([torch.zeros(movement.shape[0], 1).to(movement.device),
                              mask], dim=1)

        movement = torch.cat([self.motion_token.unsqueeze(0).unsqueeze(0).expand(movement.shape[0],-1,-1),
                              movement], dim=1)
        
        return self.trm_encoder.forward(src=movement, src_key_padding_mask=mask)[:,0:1,:]
    
    

class MotionTextMatchTHORLit(L.LightningModule):
    def __init__(self, cfg:OmegaConf) -> None:
        super().__init__()
        self.cfg = cfg
        self.movement_encoder = MovementAutoEncoderLit.load_from_checkpoint(
            checkpoint_path=cfg.motiontextmatch.movement_encoder_ckpt,
            cfg = cfg
        ).encoder
        
        self.motion_encoder = MotionEncoderTHOR(
            d_model=cfg.motiontextmatch.dim_movement_latent,
            nhead=cfg.motiontextmatch.nhead,
            nlayer=cfg.motiontextmatch.nhead,
            dim_hidden=cfg.motiontextmatch.dim_motion_hidden
        )
        
        self.input_proj = nn.Linear(cfg.motiontextmatch.dim_pose,
                                    cfg.motiontextmatch.dim_movement_latent)
        
        self.text_encoder = TextEncoderTHOR(dim_hidden=cfg.motiontextmatch.dim_text_hidden)
        
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        for p in self.movement_encoder.parameters():
            p.requires_grad = False
    
        self.contrastive_loss = ContrastiveLoss()

        self.evaluator = HOIT2MMetrics(diversity_times=30)
        
        self.max_motion_len = cfg.data.max_motion_len
        # self.max_ds_len = cfg.data.max_ds_len
        self.max_ds_len = cfg.data.max_ds_len
        # self.motion_optimizer, self.text_optimizer = self.configure_optimizers()
        
    def get_pad_mask(self, motion_len:torch.Tensor):
        """ Return mask for motion len, 1 for mask 0 for unmask
        Args:
            motion_len (torch.Tensor): [B,] long
        """
        B = motion_len.shape[0]
        mask = torch.arange(start=0, end=self.max_ds_len).unsqueeze(0).expand(B,-1).to(motion_len.device) >= motion_len.unsqueeze(-1)
        return mask
        
        
        
    def training_step(self, batch, batch_idx):
        motion = batch['motion'][:, :, :self.cfg.motiontextmatch.dim_pose]
        text = batch['text']

        motion_len = batch['length']
                
        align_idx = np.argsort(motion_len.data.tolist())[::-1].copy()
        
        motion = motion[align_idx]
        motion_len = motion_len[align_idx]

        '''Movement Encoding'''
        movements = self.movement_encoder(motion).detach()
        motion_len = motion_len // 4
        
        # assert motion_len.max() <= movements.shape[1], motion_len
        # movements = self.input_proj(motion)
        

        motion_embedding = self.motion_encoder.forward(
            movement=movements,
            mask=self.get_pad_mask(motion_len=motion_len)
        ).squeeze(1)

        '''Text Encoding'''
        text_embedding = self.text_encoder(text)
        text_embedding = text_embedding.clone()[align_idx]
        
        
        batch_size = text_embedding.shape[0]
        '''Positive pairs'''
        pos_labels = torch.zeros(batch_size).to(text_embedding.device)
        loss_pos = self.contrastive_loss.forward(text_embedding, motion_embedding, pos_labels)  
        
        '''Negative Pairs, shifting index'''
        neg_labels = torch.ones(batch_size).to(text_embedding.device)
        shift = np.random.randint(0, batch_size-1)
        new_idx = np.arange(shift, batch_size + shift) % batch_size
        mis_motion_embedding = motion_embedding.clone()[new_idx]
        loss_neg = self.contrastive_loss.forward(text_embedding, mis_motion_embedding, neg_labels)
        loss = loss_pos + loss_neg
        
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/loss_pos', loss_pos, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/loss_neg', loss_neg, on_step=True, on_epoch=True, prog_bar=True)
        
        return loss

    def training_step_nxloss(self, batch, batch_idx):
        motion = batch['motion'][:, :, :self.cfg.motiontextmatch.dim_pose]
        text = batch['text']

        motion_len = batch['length']
                
        align_idx = np.argsort(motion_len.data.tolist())[::-1].copy()
        
        motion = motion[align_idx]
        motion_len = motion_len[align_idx]

        '''Movement Encoding'''
        movements = self.movement_encoder(motion).detach()
        motion_len = motion_len // 4
        
        assert motion_len.max() <= movements.shape[1], motion_len
        

        motion_embedding = self.motion_encoder.forward(
            movement=movements,
            mask=self.get_pad_mask(motion_len=motion_len)
        ).squeeze(1)

        '''Text Encoding'''
        text_embedding = self.text_encoder(text)
        text_embedding = text_embedding.clone()[align_idx]
        
        
        loss = nt_xent_loss(motion_embedding, text_embedding)
        
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        
        return loss
        
    def validation_step(self, batch, batch_idx):
        motion = batch['motion'][:, :, :self.cfg.motiontextmatch.dim_pose]
        text = batch['text']
        motion_len = batch['length']

        align_idx = np.argsort(motion_len.data.tolist())[::-1].copy()
        
        motion = motion[align_idx]
        motion_len = motion_len[align_idx]

        '''Movement Encoding'''
        movements = self.movement_encoder(motion).detach()
        motion_len = motion_len // 4
        
        # assert motion_len.max() <= movements.shape[1], motion_len
        # movements = self.input_proj(motion)
        

        motion_embedding = self.motion_encoder.forward(
            movement=movements,
            mask=self.get_pad_mask(motion_len=motion_len)
        ).squeeze(1)

        '''Text Encoding'''
        text_embedding = self.text_encoder.forward(text)
        text_embedding = text_embedding.clone()[align_idx]
        
        batch_size = text_embedding.shape[0]
        '''Positive pairs'''
        pos_labels = torch.zeros(batch_size).to(text_embedding.device)
        loss_pos = self.contrastive_loss.forward(text_embedding, motion_embedding, pos_labels)  
        
        
        '''Negative Pairs, shifting index'''
        neg_labels = torch.ones(batch_size).to(text_embedding.device)
        shift = np.random.randint(0, batch_size-1)
        new_idx = np.arange(shift, batch_size + shift) % batch_size
        mis_motion_embedding = motion_embedding.clone()[new_idx]
        loss_neg = self.contrastive_loss.forward(text_embedding, mis_motion_embedding, neg_labels)
        loss = loss_pos + loss_neg
        
        self.log('val/val_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('val/val_loss_pos', loss_pos, on_step=True, on_epoch=True, prog_bar=True)
        self.log('val/val_loss_neg', loss_neg, on_step=True, on_epoch=True, prog_bar=True)
        
        self.evaluator.update(
            text_embeddings=text_embedding.float().detach().cpu(),
            recmotion_embeddings=motion_embedding.detach().cpu(),
            gtmotion_embeddings=motion_embedding.detach().cpu(),
            lengths=batch['length'].detach().cpu().long().numpy().tolist()
        )

    def validation_step_nxloss(self, batch, batch_idx):
        motion = batch['motion'][:, :, :self.cfg.motiontextmatch.dim_pose]
        text = batch['text']
        motion_len = batch['length']

        align_idx = np.argsort(motion_len.data.tolist())[::-1].copy()
        
        motion = motion[align_idx]
        motion_len = motion_len[align_idx]

        '''Movement Encoding'''
        movements = self.movement_encoder.forward(motion).detach()
        motion_len = motion_len // 4
        
        assert motion_len.max() <= movements.shape[1], motion_len
        

        motion_embedding = self.motion_encoder.forward(
            movement=movements,
            mask=self.get_pad_mask(motion_len=motion_len)
        ).squeeze(1)

        '''Text Encoding'''
        text_embedding = self.text_encoder.forward(text)
        text_embedding = text_embedding.clone()[align_idx]
        
        batch_size = text_embedding.shape[0]

        
        
        loss = nt_xent_loss(motion_embedding, text_embedding)
        
        self.log('val/val_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        
        self.evaluator.update(
            text_embeddings=text_embedding.float().detach().cpu(),
            recmotion_embeddings=motion_embedding.detach().cpu(),
            gtmotion_embeddings=motion_embedding.detach().cpu(),
            lengths=batch['length'].detach().cpu().long().numpy().tolist()
        ) 

    # def on_train_epoch_start(self) -> None:
    #     self.evaluator.load_model(
    #         movement_encoder=self.movement_encoder,
    #         motion_encoder=self.motion_encoder,
    #         text_encoder=self.text_encoder
    #     )
    
    def on_validation_epoch_end(self) -> None:
        result_dict = self.evaluator.compute()
        self.log('eval/rp-top1', result_dict['gt_R_precision_top_1'])        
        self.log('eval/rp-top2', result_dict['gt_R_precision_top_2'])        
        self.log('eval/rp-top3', result_dict['gt_R_precision_top_3'])
        self.log('eval/multimodal_distance', result_dict['gt_Matching_score'])
        del self.evaluator
        self.evaluator = HOIT2MMetrics(diversity_times=30)
        


    def configure_optimizers(self):
        motion_optimizer = torch.optim.AdamW(params=self.motion_encoder.parameters(),lr=self.cfg.motiontextmatch.train.lr)
        return motion_optimizer
    
    def encode(self, motion:torch.Tensor, text:list, length:torch.Tensor):

        align_idx = np.argsort(length.data.tolist())[::-1].copy()
        
        motion = motion[align_idx]
        length = length[align_idx]

        '''Movement Encoding'''
        movements = self.movement_encoder.forward(motion).detach()
        length = length // 4        

        motion_embedding = self.motion_encoder.forward(
            movement=movements,
            mask=self.get_pad_mask(motion_len=length)
        ).squeeze(1)

        '''Text Encoding'''
        text_embedding = self.text_encoder.forward(text)
        text_embedding = text_embedding.clone()[align_idx]
        
        return motion_embedding, text_embedding