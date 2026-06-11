from src.model.backbone.mlp import MLPBlock
import torch
import math
from torch import nn, Tensor
from lightning import LightningModule
from src.model.constraints.hoi_constraint import HOILoss
from mamba_ssm import Mamba
import torch.nn.functional as F


class HOIVAE(LightningModule):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        
        self.d_input = cfg.VAE.d_input
        self.clip_size = cfg.VAE.clip_size
        self.max_ds_len = self.cfg.data.max_len // self.clip_size
        
        self.d_model = cfg.VAE.TRM.d_model
        
        self.in_proj = nn.Linear(self.clip_size*self.d_input, self.d_model)
        
        self.point_proj = nn.Linear(self.cfg.pointnet.d_point, self.d_model)
        
        
        self.mu_encoder = nn.Sequential(
            *([MLPBlock(d_input=self.d_model, d_model=self.d_model,
                                 d_ffn=4 * self.d_model)
             for i in range(3)] + [nn.Linear(2 * self.d_model, self.d_model)]
            )
        )

        self.logvar_encoder = nn.Sequential(
            *([MLPBlock(d_input=self.d_model, d_model=self.d_model,
                                 d_ffn=4 * self.d_model)
             for i in range(3)] + [nn.Linear(2 * self.d_model, self.d_model)]
            )
        )
        
        self.decoder = nn.Sequential(
            *[MLPBlock(d_input=self.d_model, d_model=0, d_ffn=4 * self.d_model)
             for i in range(3)]
        )
        
        self.refine_layer = Mamba(d_model=self.d_model)
        
        self.out_proj = nn.Linear(self.d_model, self.clip_size * self.d_input)
        self.beta_kl = 0.0001
        
        if hasattr(cfg.VAE, 'margin'):
            self.margin = cfg.VAE.margin
            self.lambda_trip = cfg.lambda_trip
        
        
        self.joint_loss = HOILoss(cfg=cfg)
        
        
        
    def encode(self, motion:Tensor, point:Tensor):
        ''' motion [B, L, din]
            point [B, dim=1024]
        '''
        B, L, E = motion.shape
        motion = motion.reshape((B, -1, self.clip_size * self.d_input))
        # [B, l, cs * din]
        motion = self.in_proj.forward(motion) # [B, l, d_model]
        point = self.point_proj.forward(point.unsqueeze(1).expand(-1, motion.shape[1],-1)) # B, l, dmodel
        
        mu = self.mu_encoder.forward(torch.cat([motion, point], dim=-1))
        logvar = self.logvar_encoder.forward(torch.cat([motion, point], dim=-1))
        
        latent_dist = torch.distributions.Normal(mu, logvar.exp().pow(0.5))
        latent_z = latent_dist.rsample()
        return latent_z, mu, logvar
    
    def decode(self, latent):
        '''latent [B, l, E]'''
        motion = self.decoder.forward(latent)
        motion = self.refine_layer.forward(hidden_states=motion)
        motion = self.out_proj.forward(motion)
        motion = motion.reshape(-1, self.max_ds_len, self.clip_size, self.d_input)
        motion = motion.reshape(-1, self.max_ds_len * self.clip_size, self.d_input)
        return motion
        
        
        
        
    def forward(self, motion, point):
        latent, mu, logvar = self.encode(motion=motion, point=point)
        motion_rec = self.decode(latent=latent)
        
        return motion_rec, motion, latent, mu, logvar
        
        
        
    def training_step(self, batch):
        motion_rec, motion, latent , mu, logvar = self.forward(
            motion=batch['motion'][:,:,:self.d_input],
            point=batch['point_feature']
        )
        trip_loss = 0
        
        if hasattr(self.cfg.VAE, 'margin'):
            latent_p = self.encode(motion=batch['p_motion'][...,:self.d_input], 
                                   point=batch['point_feature'])[0]
            
            latent_n = self.encode(motion=batch['n_motion'][...,:self.d_input], 
                                   point=batch['point_feature'])[0]
            trip_loss = self.triplet_loss(latent, latent_p, latent_n)
        
        point_cloud = batch['point_cloud']
        
        rec_loss = nn.functional.mse_loss(motion, motion_rec)
        kl_loss = self.kl_div(mu, logvar)
        
        loss = rec_loss + self.beta_kl * kl_loss
        
        constraint_losses = self.joint_loss.forward(
            feature=motion_rec, feature_gt=motion,
            point_cloud=point_cloud
        )
        loss = loss + constraint_losses['constraint_loss'] * 0.4 + trip_loss * self.lambda_trip
        for loss_type in constraint_losses.keys():
            self.log('train/'+loss_type, constraint_losses[loss_type])
        self.log('train/rec_loss', rec_loss)
        self.log('train/kl_loss', kl_loss)
        self.log('train/trip_loss', trip_loss)
        
        return loss
    
    def kl_div(self, mu:Tensor, logvar:Tensor):
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return kl_loss
    
    def triplet_loss(self, anchor: Tensor, positive:Tensor, negative: Tensor):
        positive_distance = F.pairwise_distance(anchor, positive, p=2)
        negative_distance = F.pairwise_distance(anchor, negative, p=2)
        loss = torch.relu(positive_distance - negative_distance + self.margin)
        return loss.mean()
    
    def validation_step(self, batch):
        motion_rec, motion, latent , mu, logvar = self.forward(
            motion=batch['motion'][:,:,:self.d_input],
            point=batch['point_feature']
        )
        trip_loss = 0
        
        if hasattr(self.cfg.VAE, 'margin'):
            latent_p = self.encode(motion=batch['p_motion'][...,:self.d_input], 
                                   point=batch['point_feature'])[0]
            
            latent_n = self.encode(motion=batch['n_motion'][...,:self.d_input], 
                                   point=batch['point_feature'])[0]
            trip_loss = self.triplet_loss(latent, latent_p, latent_n)
        
        
        point_cloud = batch['point_cloud']
        
        rec_loss = nn.functional.mse_loss(motion, motion_rec)
        kl_loss = self.kl_div(mu, logvar)
        
        loss = rec_loss + self.beta_kl * kl_loss
        
        constraint_losses = self.joint_loss.forward(
            feature=motion_rec, feature_gt=motion,
            point_cloud=point_cloud
        )
        loss = loss + constraint_losses['constraint_loss'] * 0.4 + trip_loss * self.lambda_trip
        for loss_type in constraint_losses.keys():
            self.log('val/'+loss_type, constraint_losses[loss_type])
        self.log('val/rec_loss', rec_loss)
        self.log('val/kl_loss', kl_loss)
        self.log('val/trip_loss', trip_loss)
    

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(params=self.parameters(),
                                 lr=self.cfg.VAE.train.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=100, gamma=0.9)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": 'epoch',
                "frequency": 1,
                # If "monitor" references validation metrics, then "frequency" should be set to a
                # multiple of "trainer.check_val_every_n_epoch".
            }
        }