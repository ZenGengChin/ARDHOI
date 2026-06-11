import math
from typing import Tuple

import torch
from lightning import LightningModule
from src.model.fmamba.fmamba import Mamba, MambaConfig, SkipMamba
from torch import Tensor, nn
import itertools

class motion_vae_mamba(LightningModule):
    """ This is a motion based vae
    """
    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        
        self.dim_input = self.cfg.mamba_vae.dim_input
        
        if self.cfg.mamba_vae.use_trm:
            self.trm_encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.cfg.trm_cfg.d_model,
                nhead=self.cfg.trm_cfg.nhead,
                dim_feedforward=self.cfg.trm_cfg.dim_feedforward,
                batch_first=True
            )
            self.encoder = nn.TransformerEncoder(
                encoder_layer=self.trm_encoder_layer,
                num_layers=self.cfg.trm_cfg.n_layers,
            )
            self.trm_encoder_layer = nn.TransformerDecoderLayer(
                d_model=self.cfg.trm_cfg.d_model,
                nhead=self.cfg.trm_cfg.nhead,
                dim_feedforward=self.cfg.trm_cfg.dim_feedforward,
                batch_first=True
            )
            self.encoder = nn.TransformerDecoder(
                decoder_layer=self.trm_encoder_layer,
                num_layers=self.cfg.trm_cfg.n_layers,
            )
            
        else:
            self.encoder = mamba_encoder(cfg=self.cfg)
            self.decoder = mamba_decoder(cfg=self.cfg)
        
        self.recon_loss = nn.MSELoss()
        self.lambda_kl = self.cfg.mamba_vae.lambda_kl

    @staticmethod
    def kl_loss(mu:Tensor, logvar:Tensor):
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return kl_loss
        
    def encode(self, motion:Tensor)->Tuple[Tensor, Tensor]:
        return self.encoder.forward(motion=motion)
    
    def decode(self, latent:Tensor):
        return self.decoder.forward(latent=latent)

    
    def training_step(self, batch):
        motion = batch['motion'][...,:self.dim_input]
        mu, logvar = self.encode(motion=motion)
        latent = mu + logvar.exp().pow(0.5) * torch.randn_like(logvar) # reparameterize
        motion_rec = self.decode(latent=latent)
        
        rec_loss = self.recon_loss.forward(motion, motion_rec)
        kl_loss = self.kl_loss(mu, logvar)
        
        loss = rec_loss + self.lambda_kl * kl_loss
        
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/kl_loss', kl_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/rec_loss', rec_loss, on_step=True, on_epoch=True, prog_bar=True)
        
        return loss
        
    def validation_step(self, batch):
        motion = batch['motion'][...,:self.dim_input]
        mu, logvar = self.encode(motion=motion)
        latent = mu + logvar.exp().pow(0.5) * torch.randn_like(logvar) # reparameterize
        motion_rec = self.decode(latent=latent)
        
        rec_loss = self.recon_loss.forward(motion, motion_rec)
        kl_loss = self.kl_loss(mu, logvar)
        
        loss = rec_loss + self.lambda_kl * kl_loss
        
        self.log('val/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('val/kl_loss', kl_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('val/rec_loss', rec_loss, on_step=True, on_epoch=True, prog_bar=True)
    
    def configure_optimizers(self):
        return torch.optim.AdamW(params=itertools.chain(
                                        self.encoder.parameters(),
                                        self.decoder.parameters()),
                                 lr=self.cfg.mamba_vae.train.lr)
    

class mamba_encoder(nn.Module):
    """ This is a mmaba encoder.
    """
    
    def __init__(self, cfg) -> None:
        super().__init__()
        
        self.cfg = cfg
        self.dim_latent = cfg.mamba_vae.dim_latent
        self.latent_size = cfg.mamba_vae.latent_size
        self.skip = cfg.mamba_vae.skip
        self.keep_latent = cfg.mamba_vae.keep_latent
        
        self.mamba_cfg = self.cfg.mamba_config
        self.mamba_cfg.n_layers = self.cfg.mamba_vae.encoder.nlayer
        self.mamba_cfg.d_inner = self.mamba_cfg.expand_factor * self.mamba_cfg.d_model
        if self.mamba_cfg.dt_rank == 'auto':
            self.mamba_cfg.dt_rank = math.ceil(self.mamba_cfg.d_model / 16)
        
        self.input_proj = nn.Linear(cfg.mamba_vae.dim_input, cfg.mamba_vae.dim_latent)
        
        if not self.skip:
            self.mamba = Mamba(config=self.mamba_cfg)
        else:
            self.mamba = SkipMamba(config=self.mamba_cfg)
            
        self.motion_tokens = nn.Parameter(torch.randn(self.latent_size*2, self.dim_latent))
        
    def forward(self, motion:Tensor)->Tuple[Tensor, Tensor]:
        """
        Args:
            motion (Tensor): [B, L, E]
        """
        B, L, E = motion.shape
        motion_tokens = torch.tile(self.motion_tokens[None,:,:], (B, 1, 1))
        motion = self.input_proj(motion)
        motion = torch.cat([motion, motion_tokens], dim=1)
        mu_logvar = self.mamba.forward(motion)[:,-2*self.latent_size:,:]
        mu, logvar = mu_logvar[:,:self.latent_size,:], mu_logvar[:,self.latent_size:,:]
        
        return mu, logvar

class mamba_decoder(nn.Module):
    """ This is a mmaba encoder.
    """
    
    def __init__(self, cfg) -> None:
        super().__init__()
        
        self.cfg = cfg
        self.dim_latent = cfg.mamba_vae.dim_latent
        self.latent_size = cfg.mamba_vae.latent_size
        self.skip = cfg.mamba_vae.skip
        self.keep_latent = cfg.mamba_vae.keep_latent
        self.motion_length = cfg.data.motion_length
        
        self.mamba_cfg = self.cfg.mamba_config
        self.mamba_cfg.n_layers = self.cfg.mamba_vae.decoder.nlayer
        self.mamba_cfg.d_inner = self.mamba_cfg.expand_factor * self.mamba_cfg.d_model
        if self.mamba_cfg.dt_rank == 'auto':
            self.mamba_cfg.dt_rank = math.ceil(self.mamba_cfg.d_model / 16)
        
        self.out_proj = nn.Linear(cfg.mamba_vae.dim_latent, cfg.mamba_vae.dim_input)
        
        if not self.skip:
            self.mamba = Mamba(config=self.mamba_cfg)
        else:
            self.mamba = SkipMamba(config=self.mamba_cfg)
            
        self.motion_tokens = nn.Parameter(torch.randn(self.motion_length, self.dim_latent))
        
    def forward(self, latent:Tensor):
        """
        Args:
            motion (Tensor): [B, L, E]
        """
        B, L, E = latent.shape
        
        motion_tokens = torch.tile(self.motion_tokens[None,:,:], (B, 1, 1))
        x = torch.cat([latent, motion_tokens], dim=1)
        if self.keep_latent:
            for layer in self.mamba.layers:
                x[:,:L,:] = latent
                x = layer.forward(x)
        else:
            x = self.mamba.forward(x)
            
        return self.out_proj.forward(x[:,L:,:])