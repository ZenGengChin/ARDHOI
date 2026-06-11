import torch
from lightning import LightningModule
from mamba_ssm import Mamba
from mamba_ssm.models.mixer_seq_simple import create_block
from mamba_ssm.modules.mamba_simple import Block
from omegaconf import OmegaConf
from src.utils.model_utils.populate_params import populate_params, filter_params
from torch import Tensor, nn
from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
from src.model.klvae.joint_loss import joint_loss
from src.model.klvae.klvae import PositionalEncoding

""" Implementation of MotionMamba (Momba)
"""

class Momba(nn.Module):
    def __init__(self, cfg:OmegaConf, nlayer:int) -> None:
        
        super().__init__()
        self.nlayer = nlayer
        self.ssm_cfg = filter_params(cls=Mamba, params=cfg.mamba_config)
        del self.ssm_cfg['d_model']
        
        self.rms_norm = cfg.mamba_config.rms_norm
        self.fused_add_norm = cfg.mamba_config.fused_add_norm
        self.norm_epsilon = cfg.mamba_config.norm_epsilon
        
        self.d_model = cfg.mamba_config.d_model
        self.d_input = cfg.mamba_config.d_input
        
        # self.input_proj = nn.Linear(self.d_input, self.d_model)
        
        self.skip = cfg.mamba_config.skip
        
        
        if self.skip:
            
            assert self.nlayer % 2 == 1
            self.nhalflayer = self.nlayer // 2
            
            self.skip_proj = nn.ModuleList(
                [
                    nn.Linear(2*self.d_model, self.d_model)
                    for i in range(self.nhalflayer)
                ]
            )

        
        self.layers = nn.ModuleList(
            [
                create_block(
                    d_model=self.d_model,
                    ssm_cfg=self.ssm_cfg,
                    layer_idx=i
                )
                for i in range(self.nlayer)
            ]
        )
        
        self.norm_f = (nn.LayerNorm if not self.rms_norm else RMSNorm)(
            self.d_model, eps=self.norm_epsilon
        )

    def forward(self, x:Tensor, inference_params=None):
        """
        Args:
            x (Tensor): _description_
            inference_params (_type_, optional): _description_. Defaults to None.

        Returns:
            hidden_states: _description_
        """
        
        hidden_states = x
        residual = None
        
        if not self.skip:
            for layer in self.layers:
                hidden_states, residual = layer.forward(
                    hidden_states, residual, inference_params=inference_params
                )
            if not self.fused_add_norm:
                residual = (hidden_states + residual) if residual is not None else hidden_states
                hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
            else:
                # Set prenorm=False here since we don't need the residual
                fused_add_norm_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
                hidden_states = fused_add_norm_fn(
                    hidden_states,
                    self.norm_f.weight,
                    self.norm_f.bias,
                    eps=self.norm_f.eps,
                    residual=residual,
                    prenorm=False,
                    residual_in_fp32=self.residual_in_fp32,
                )
        
        else:
            layer_outputs = []            
            for i in range(self.nhalflayer):
                hidden_states, residual = self.layers[i].forward(
                    hidden_states, residual, inference_params=inference_params
                )
                layer_outputs.append(hidden_states)
                
            hidden_states, residual = self.layers[self.nhalflayer].forward(
                hidden_states, residual, inference_params=inference_params
            )
            
            for i in range(self.nhalflayer + 1, 2 * self.nhalflayer + 1):
                hidden_states, residual = self.layers[i].forward(
                    hidden_states, residual, inference_params=inference_params
                )
                hidden_states = self.skip_proj[self.nlayer - i - 1].forward(
                    torch.cat([layer_outputs.pop(), hidden_states], dim=-1)
                )
                
            if not self.fused_add_norm:
                residual = (hidden_states + residual) if residual is not None else hidden_states
                hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
            else:
                # Set prenorm=False here since we don't need the residual
                fused_add_norm_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
                hidden_states = fused_add_norm_fn(
                    hidden_states,
                    self.norm_f.weight,
                    self.norm_f.bias,
                    eps=self.norm_f.eps,
                    residual=residual,
                    prenorm=False,
                    residual_in_fp32=self.residual_in_fp32,
                )
        
        return hidden_states
        

class MambaMAE(LightningModule):
    def __init__(self,
                 cfg:OmegaConf):

        super().__init__()
        
        self.mamba = Momba(cfg=cfg, nlayer=cfg.mamba_mae.nlayer)
        
        self.cfg = cfg
        
        self.downsample = cfg.mamba_mae.downsample
        self.max_motion_len = cfg.data.max_motion_len
        
        self.d_input = self.mamba.d_input
        self.d_model = self.mamba.d_model
        
        self.input_proj = nn.Linear(self.d_input, self.d_model)
        self.output_proj = nn.Linear(self.d_model, self.d_input)
        
        self.joint_loss = joint_loss(dataset=self.cfg.data.name, normed=True if cfg.data.normed else False,
                                     rotation_style=cfg.data.rotation_style)
        
        self.rec_loss = nn.SmoothL1Loss()
        
        self.beta_joint = cfg.mamba_mae.beta_joint
        
    
    def forward(self, motion:Tensor, length:Tensor):
        motion = self.down_sample_mask(motion=motion)
        length_mask = self.get_length_mask(length=length).to(motion.dtype)
        # 1 for unmask, 0 for mask
        motion = self.input_proj(motion)
        motion = self.mamba.forward(x=motion)
        motion = self.output_proj(motion)
        
        motion = motion * length_mask
        return motion
    
    def down_sample_mask(self, motion: Tensor):
        """ Downsample the motion with certain and mask

        Args:
            motion (Tensor): [B, L, E] -> [B, L, E]
        """
        motion_ds = torch.zeros_like(motion).to(motion.device)
        motion_ds[:,::int(1/self.downsample),:] = self.down_sample(motion=motion)
        
        return motion_ds
    
    def down_sample(self, motion: Tensor):
        """ Downsample the motion with certain 

        Args:
            motion (Tensor): [B, L, E] -> [B, L * ds, E]
        """
        return  motion[:,::int(1/self.downsample),:]
    
    def get_length_mask(self, length: Tensor):
        mask = torch.arange(0, self.max_motion_len,device=length.device).unsqueeze(0).expand(
            (length.shape[0], -1)
        ) < length.unsqueeze(-1) # [B, L]
        return mask.unsqueeze(-1) # [B, L, 1]
        
    
    def training_step(self, batch):
        motion = batch['motion'][:,:,:self.d_input]
        motion_rec= self.forward(motion=motion, length=batch['length'])
        
        rec_loss = self.rec_loss.forward(motion, motion_rec)
        j_loss = self.joint_loss.forward(motion_rec, motion)
        
        loss = rec_loss + self.beta_joint * j_loss
        
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train/rec_loss', rec_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train/j_loss', j_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        
        return loss
    
    
    def validation_step(self, batch):
        motion = batch['motion'][:,:,:self.d_input]
        motion_rec= self.forward(motion=motion, length=batch['length'])
        
        rec_loss = self.rec_loss.forward(motion, motion_rec)
        j_loss = self.joint_loss.forward(motion_rec, motion)
        
        loss = rec_loss  + self.beta_joint * j_loss
        
        self.log('val/loss', loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val/rec_loss', rec_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val/j_loss', j_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        
        
    def configure_optimizers(self):
        return torch.optim.AdamW(params=self.parameters(),
                                 lr=self.cfg.mamba_mae.train.lr)
        
        
from src.model.klvae.klvae import KFUVAE
from src.utils.model_utils.mlp import MLP


class MambaMVAE(MambaMAE, KFUVAE):
    def __init__(self, cfg: OmegaConf):
        # super().__init__(cfg)
        LightningModule.__init__(self)
        
        self.cfg = cfg

        self.downsample = cfg.mamba_mvae.downsample
        self.max_motion_len = cfg.data.max_motion_len
        self.latent_size = int(1/self.downsample)
        self.d_model = cfg.mamba_config.d_model
        self.d_input = cfg.mamba_config.d_input
        
        # self.latent_proj = MLP(input_size=self.d_model,
        #                        hidden_size=4 * self.d_model,
        #                        output_size=2 * self.d_model)
        
        self.latent_proj = nn.Linear(self.d_model, 2* self.d_model)
        
        self.input_proj = nn.Linear(self.d_input, self.d_model)

        self.output_proj = nn.Linear(self.d_model, self.d_input)
        
        self.encoder = Momba(cfg=cfg)
        self.decoder = Momba(cfg=cfg)
        
        self.rec_loss = nn.SmoothL1Loss()
        self.joint_loss = joint_loss(dataset=self.cfg.data.name, 
                                     normed=True if cfg.data.normed else False,
                                     rotation_style=cfg.data.rotation_style)
        
        self.beta_kl = cfg.mamba_mvae.beta_kl
        self.beta_joint = cfg.mamba_mvae.beta_joint
    
    
    def forward(self, motions: Tensor, lengths:Tensor):
        motion = self.input_proj(motions)
        motion = self.encoder.forward(motion)
        motion_ds = self.down_sample(motion=motion)
        mu_logvar = self.latent_proj(motion_ds)
        mu = mu_logvar[:,:,:self.d_model]
        logvar = mu_logvar[:,:,self.d_model:]
        latent_dist = torch.distributions.Normal(mu, logvar.exp().pow(0.5))
        latent_z = latent_dist.rsample()
        
        motion_rec = torch.zeros_like(motion).to(motions.device)
        motion_rec[:,::int(1/self.downsample),:] = latent_z
        motion_rec = self.decoder.forward(motion_rec)
        motion_rec = self.output_proj(motion_rec)
        
        length_mask = self.get_length_mask(length=lengths).to(motions.dtype)
        motion_rec = motion_rec * length_mask
        
        return motion_rec, motions, latent_z, mu, logvar
        
        
        
    def training_step(self, batch):
        return KFUVAE.training_step(self, batch)
    
    def validation_step(self, batch):
        return KFUVAE.validation_step(self, batch)
    
    def configure_optimizers(self):
        return torch.optim.AdamW(params=self.parameters(),
                                 lr=self.cfg.mamba_mvae.train.lr)
        
        
from torch.nn import MultiheadAttention
from typing import List
from transformers import CLIPModel, CLIPProcessor
from src.utils.model_utils.embeddings import Timesteps, TimestepEmbedding

class MambaDenoiser(nn.Module):
    def __init__(self, cfg:OmegaConf) -> None:
        super().__init__()
        self.mamba_cfg = cfg
        self.nlayer = cfg.mamba_denoiser.nlayer
        # self.mamba_cfg.mamba_config.n_layers = cfg.mamba_denoser.n_layers
        self.mamba = Momba(cfg=self.mamba_cfg, nlayer=self.nlayer)
        
        self.d_input = cfg.mamba_denoiser.d_input
        self.d_model = cfg.mamba_config.d_model
        self.d_text = cfg.text_encoder.d_text
        
        self.max_motion_len = cfg.data.max_motion_len
        self.max_ds_len = int(self.max_motion_len * cfg.mamba_denoiser.downsample)
        
        self.input_proj = nn.Linear(self.d_input, self.d_model)
        self.output_proj = nn.Linear(self.d_model, self.d_input)
        self.text_proj = nn.Linear(self.d_text, self.d_model)
        
        self.fusion = cfg.mamba_denoiser.fusion
        self.downsample = cfg.mamba_denoiser.downsample
        
        
        if self.fusion == 'attention':
            self.mha = MultiheadAttention(
                embed_dim=cfg.mamba_config.d_model,
                num_heads=self.mamba_denoiser.nheads,
                dropout=self.mamba_denoiser.dropout,
                batch_first=True
            )
            self.pe = PositionalEncoding(d_model=self.d_model, max_seq_len=self.max_ds_len)
        
        elif self.fusion in ['add', 'concat']:
            pass
        else:
            raise NotImplementedError
        
        ''' Text Encoder'''
        self.tokenizer = CLIPProcessor.from_pretrained(cfg.text_encoder.path)
        self.text_encoder = CLIPModel.from_pretrained(cfg.text_encoder.path)
        
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        
        '''Timestep Embedding'''
        self.time_proj = Timesteps(self.d_model,False,0)
        self.time_embedding = TimestepEmbedding(self.d_model,
                                                    self.latent_dim).to(self.device)
        
        
    def forward(self, motion:Tensor, text:List[str], length:Tensor, time:Tensor):
        """
        Args:
            motion (Tensor):  motion [B, dowsample * L, d_input]
                This motion should be noised first.
            text (List[str]): text description
            length (Tensor): length of long [B, ]
            time (Tensor): time step, should be int length of [B, 1]
        """
        feature = self.input_proj.forward(motion)
        
        tokens = self.tokenizer(text, return_tensors='pt',padding=True,
                                truncation=True).to(motion.device)
        text_feature = self.text_encoder.get_text_features(**tokens).pooler_output
        
        time_feature = self.time_embedding(self.time_proj(time)).unsqueeze(1) # [B, 1, E]
        feature = torch.cat([time_feature, feature], dim=1)
        
        padding_mask = self.get_length_mask(length=length)
        
        if self.fusion == 'attention':
            feature = self.pe.forward(feature)
            
            feature = self.mha.forward(
                query=feature, key=text_feature, value=text_feature,
                key_padding_mask=padding_mask
            )
            feature = self.mamba.forward(feature)
            
        elif self.fusion == 'add':
            feature = feature + text_feature.unsqueeze(1)
        
        elif self.fusion == 'concat':
            feature = torch.cat([text_feature.unsqueeze(1), feature], dim=1)
            feature = feature[:,1:,:]
        else:
            raise NotImplementedError
        
        feature = self.output_proj.forward(feature)[:,1:]
        return  # epsilon added
            
    

    def get_length_mask(self, length: Tensor):
        ''' For [B, ds * L, E]'''
        mask = torch.arange(0, self.max_ds_len,device=length.device).unsqueeze(0).expand(
            (length.shape[0], -1).float()
        ) < (length * self.downsample).float().unsqueeze(-1) # [B, l]
        return mask