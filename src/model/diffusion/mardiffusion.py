import torch

from torch import nn, Tensor
from diffusers import (DDIMScheduler, DDPMScheduler,
                       DPMSolverMultistepScheduler, DPMSolverSDEScheduler)

from lightning import LightningModule
from src.model.fmamba.momba import MambaDenoiser, MambaMAE
from omegaconf import OmegaConf
from src.model.backbone.mlp import MLPDenoiser
from src.model.backbone.mlp import CAMLPDenoiser


from transformers import CLIPModel, CLIPProcessor
from src.utils.model_utils.embeddings import Timesteps, TimestepEmbedding, PositionalEncoding
import numpy as np
import inspect

from src.eval.metrics.t2m_metrics import HOIT2MMetrics
from src.eval.model.thor_encoder import MotionTextMatchTHORLit
from src.eval.model.movement_encoder import MovementAutoEncoderLit

from src.model.constraints.hoi_constraint import HOILoss

from src.model.fmamba.fmamba import Mamba


class ardiffusion(LightningModule):
    """ This is the modified version of ardiff, which works but requires 
        large MLP to work.
    """
    def __init__(self, cfg:OmegaConf) -> None:
        super().__init__()
        
        self.cfg = cfg
        
        self.clip_size = cfg.ardiff.clip_size
        self.max_ds_len = cfg.data.max_len // self.clip_size
        
        self.d_model = cfg.ardiff.d_model
        self.d_input = cfg.ardiff.d_input
        
        self.trmlayer = nn.TransformerEncoderLayer(
            d_model=cfg.trm_config.d_model,
            nhead=cfg.trm_config.nhead,
            dim_feedforward=cfg.trm_config.d_ffn,
            dropout=cfg.trm_config.dropout,
            batch_first=True
        )
        
        self.arnet = nn.TransformerEncoder(
            encoder_layer=self.trmlayer,
            num_layers=cfg.ardiff.nlayer
        )
        
        self.pe = PositionalEncoding(d_model=self.d_model,max_seq_len=100)
        
        
        self.denoiser = CAMLPDenoiser(
            d_input=self.d_input,
            d_model=self.d_model,
            nlayer=cfg.ardiff.denoiser.nlayer,
            nhead=cfg.ardiff.denoiser.nhead,
            dropout=cfg.ardiff.denoiser.dropout
        )
        
        self.in_proj = nn.Linear(self.d_input * self.clip_size, self.d_model)
        
        '''Prediction type'''
        if not hasattr(cfg.ardiff, 'prediction'):
            self.prediction = 'epsilon'
        else:
            self.prediction = cfg.ardiff.prediction
        
        self.pe = PositionalEncoding(d_model=self.d_model,max_seq_len=self.max_ds_len*2)

        
        '''For scheduler'''
        self.noise_scheduler = DDPMScheduler(
                num_train_timesteps=cfg.noise_scheduler.num_train_timesteps,
                beta_start=cfg.noise_scheduler.beta_start,
                beta_end=cfg.noise_scheduler.beta_end,
                beta_schedule=cfg.noise_scheduler.beta_schedule,
                clip_sample=cfg.noise_scheduler.clip_sample,
                prediction_type=self.prediction
            )
        
        if cfg.ardiff.denoise_scheduler == 'DDIM':
            self.denoise_scheduler = DDIMScheduler(
                num_train_timesteps=cfg.noise_scheduler.num_train_timesteps,
                beta_start=cfg.noise_scheduler.beta_start,
                beta_end=cfg.noise_scheduler.beta_end,
                beta_schedule=cfg.noise_scheduler.beta_schedule,
                clip_sample=cfg.noise_scheduler.clip_sample,
                set_alpha_to_one=cfg.noise_scheduler.set_alpha_to_one,
                steps_offset=cfg.noise_scheduler.steps_offset,
                prediction_type=self.prediction
            )
        else:
            raise NotImplementedError
        
        self.guidance_scale = cfg.ardiff.guidance_scale
        self.empty_ratio = cfg.ardiff.empty_ratio
        self.do_classifier_free_guidance = self.guidance_scale > 1.0
        
        self.denoise_loss = torch.nn.MSELoss()
        
        
        ''' Text Encoder'''
        self.tokenizer = CLIPProcessor.from_pretrained(cfg.text_encoder.path)
        self.text_encoder = CLIPModel.from_pretrained(cfg.text_encoder.path)
        self.text_proj = nn.Linear(cfg.text_encoder.d_text, self.d_model)
        
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        
        '''Diffusion Timestep Embedding'''
        self.time_proj = Timesteps(self.d_model,False,0)
        self.time_embedding = TimestepEmbedding(self.d_model,
                                                self.d_model).to(self.device)
        
        
        ''' Pointnet project '''
        self.point_proj = nn.Linear(cfg.pointnet.d_point, self.d_model)

        ''' For Evaluate'''
            
        if not hasattr(cfg, 'eval'):
            return
        
        
        self.evaluator = HOIT2MMetrics(diversity_times=30)
        self.motion_text_matcher = MotionTextMatchTHORLit.load_from_checkpoint(
            checkpoint_path='ckpt/' + cfg.motiontextmatch.name + '/best.ckpt',
            cfg = cfg
        )
        
        for p in self.motion_text_matcher.parameters():
            p.requires_grad = False
        
        
        ''' For Constraint'''
        
        self.hoi_loss = HOILoss(cfg=cfg)
        
        
        
    def forward(self, motion:Tensor,
                      text:list,
                      point_feature: Tensor):
        
        B, L, E = motion.shape
        
        motion = motion.view(B, self.max_ds_len, self.clip_size, E) # [B, 30, 8, 75]
        motion = motion.reshape(B, self.max_ds_len, self.clip_size * E) # [B, 30, 600]
        
        
        text = ["" if np.random.rand(1) < self.empty_ratio else i for i in text]
        
        ''' Encode Point'''
        point_feature = point_feature.unsqueeze(1) # [B, 1, 1024]
        point_feature = self.point_proj.forward(point_feature) # [B, 1, E]
        
        '''Encode text'''
        tokens = self.tokenizer(text, return_tensors='pt',padding=True,
                                truncation=True).to(motion.device)
        
        text_feature = self.text_encoder.get_text_features(**tokens).unsqueeze(1) # [B, 1, 768]
        text_feature = self.text_proj.forward(text_feature) # [B, 1, E]
        
        '''Diffusion Time embedding'''
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (B, self.max_ds_len),
            device=motion.device).long()
        
        time_feature = self.time_embedding(
            self.time_proj(timesteps.reshape(-1,))
            ).reshape(B, self.max_ds_len, -1) # [B, n, E]
        
        ''' Sequence Time Embedding '''
        positional_feature = self.pe.pe[:,:self.max_ds_len,:].unsqueeze(0).expand(B, -1, -1)
        
        input_feature = torch.cat([
            text_feature, point_feature, self.in_proj.forward(motion[:,:-1])
        ], dim=1) # [B, 1 + n, d_model]
        
        input_feature = self.pe.forward(input_feature)
        
        causal_mask = torch.triu(torch.ones(input_feature.shape[1], 
                                             input_feature.shape[1], 
                                             dtype=torch.bool,
                                             device=motion.device), diagonal=1)
                
        causal_condition = self.arnet.forward(src=input_feature, 
                                              mask=causal_mask,
                                              is_causal=True) # [B, n+1, E]
        
        causal_condition = torch.cat([time_feature, # [B, n, d_model]
                                      positional_feature, # [B, n, d_model]
                                      text_feature.expand(-1,self.max_ds_len,-1), # [B, n, d_model]
                                      point_feature.expand(-1,self.max_ds_len,-1), # [B, n, d_model]
                                      causal_condition[:,1:]                        # [B, n, d_model]
                                      ], dim=-1).reshape(B*self.max_ds_len, 4, self.d_model) # [B* n, 4, d_model]
        
        
        noise = torch.randn(B, self.max_ds_len, self.d_input * self.clip_size).to(motion.device)
        noisy_feature = self.noise_scheduler.add_noise(motion.clone().reshape(B*self.max_ds_len, -1),
                                                       noise.reshape(-1, self.d_input * self.clip_size),
                                                       timesteps.reshape(-1,))
        
        noisy_feature = noisy_feature.reshape(B*self.max_ds_len, self.clip_size, self.d_input) # [B* 30, clip_size, d_model]

        noise_pred = self.denoiser.forward(src=noisy_feature, # [B*30, clip_size, dinput]
                                           condition=causal_condition)  # [B*30, 4, dinput]
        
        return noise.reshape(B,self.max_ds_len*self.clip_size, self.d_input), noise_pred.reshape(B,self.max_ds_len*self.clip_size, self.d_input)
        
        
    def training_step(self, batch):
        motion = batch['motion'][:,:,:self.d_input]

        text = batch['text']
        point_feature = batch['point_feature']
        point_cloud = batch['point_cloud']
        
        noise, noise_pred = self.forward(motion, text, point_feature)
        
        if self.prediction == 'epsilon':
            loss = self.denoise_loss.forward(noise, noise_pred)
            self.log('train/diff_loss', loss, prog_bar=True)
            
        elif self.prediction == 'sample':
            x0_loss = self.denoise_loss.forward(noise_pred, motion)
            loss = x0_loss 
            constraint_losses = self.hoi_loss.forward(
                feature=noise_pred, feature_gt=motion,
                point_cloud=point_cloud
            )
            loss = x0_loss + constraint_losses['constraint_loss'] * 0.2
            for loss_type in constraint_losses.keys():
                self.log('train/'+loss_type, constraint_losses[loss_type], prog_bar=True)
            self.log('train/diff_rec_loss', x0_loss, prog_bar=True)
            self.log('train/diff_loss', loss, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch):
        motion = batch['motion'][:,:,:self.d_input]

        text = batch['text']
        point_feature = batch['point_feature']
        point_cloud = batch['point_cloud']
        length = batch['length']
        
        noise, noise_pred = self.forward(motion, text, point_feature)
        
        if self.prediction == 'epsilon':
            loss = self.denoise_loss.forward(noise, noise_pred)
            self.log('val/diff_loss', loss, prog_bar=True)
            
        elif self.prediction == 'sample':
            x0_loss = self.denoise_loss.forward(noise_pred, motion)
            loss = x0_loss 
            constraint_losses = self.hoi_loss.forward(
                feature=noise_pred, feature_gt=motion,
                point_cloud=point_cloud
            )
            loss = x0_loss + constraint_losses['constraint_loss'] * 0.2
            for loss_type in constraint_losses.keys():
                self.log('val/'+loss_type, constraint_losses[loss_type], prog_bar=True)
            self.log('val/diff_rec_loss', x0_loss, prog_bar=True)
            self.log('val/diff_loss', loss, prog_bar=True)
            
            
        ''' Update evaluator '''
        
        motion_gen = self.inference(
            text=batch['text'],
            point=point_feature,
            length=length
        )
        
        motion_embedding_gen, text_embedding = self.motion_text_matcher.encode(
            motion=motion_gen,
            text=batch['text'],
            length = length
        )
        motion_embedding, _ = self.motion_text_matcher.encode(
            motion=motion,
            text=batch['text'],
            length = length
        )
        
        motion_embedding = motion_embedding.detach().cpu()
        motion_embedding_gen = motion_embedding_gen.detach().cpu()
                
        self.evaluator.update(
            text_embeddings=text_embedding.float().detach().cpu(),
            recmotion_embeddings=motion_embedding_gen,
            gtmotion_embeddings=motion_embedding,
            lengths=batch['length'].detach().cpu().long().numpy().tolist()
        ) 
        
        
    def diffusion_reverse(self,text, point, length:torch.Tensor):
        '''
        text: List[str]
        point: [B, 1024]
        length: [B]
        '''
        bs = len(text)
        if self.do_classifier_free_guidance:
            bs = bs // 2
            point = torch.cat([point] * 2, dim=0).unsqueeze(1) # 2 * B, 1, 1024
            point_feature = self.point_proj.forward(point)
        else:
            point = point.unsqueeze(1) # 2 * B, 1, 1024
            point_feature = self.point_proj.forward(point)

        tokens = self.tokenizer(text, return_tensors='pt',padding=True,
                                truncation=True).to(length.device)
        
        text_feature = self.text_encoder.get_text_features(**tokens).unsqueeze(1) # [2B, 1, 768]
        text_feature = self.text_proj.forward(text_feature) # [2B, 1, E]    
        
        condition_tokens = torch.cat([text_feature, point_feature], dim=1)
        sequence = []
        
        
        self.denoise_scheduler.set_timesteps(
            self.cfg.noise_scheduler.num_inference_timesteps)
            
        for i in range(self.max_ds_len):
            if i == 0:
                causal_condition = self.arnet.forward(src=self.pe(condition_tokens)) # [2B, 2+i,E]
            else:
                if self.do_classifier_free_guidance:
                    causal_condition = torch.cat(
                        [condition_tokens, torch.cat([self.in_proj(torch.cat(sequence, dim=1))]*2) ], dim=1
                    )
                else:
                    causal_condition = torch.cat(
                        [condition_tokens, self.in_proj(torch.cat(sequence, dim=1))], dim=1
                    )
                causal_condition = self.arnet.forward(src=self.pe(causal_condition)) # [2B, 2+i,E]
            
            motion = torch.randn(bs, 1, self.d_input * self.clip_size).to(length.device)

            
            timesteps = self.denoise_scheduler.timesteps.to(length.device)
            
            extra_step_kwargs = {}
            if "eta" in set(inspect.signature(self.denoise_scheduler.step).parameters.keys()):
                extra_step_kwargs["eta"] = self.cfg.noise_scheduler.eta
            

            
            for j, t in enumerate(timesteps):
                # expand the latents if we are doing classifier free guidance

                if self.do_classifier_free_guidance:
                    time_feature = self.time_embedding(
                        self.time_proj(t.unsqueeze(0).expand(2*bs))
                        ).reshape(2*bs,1, -1)
                else:
                    time_feature = self.time_embedding(
                        self.time_proj(t.unsqueeze(0).expand(bs))
                        ).reshape(bs,1, -1)
                
                motion_input = (torch.cat([motion] * 2, dim=0) 
                                if self.do_classifier_free_guidance else motion) # [2B, 1, cs * clip]
                
                
                denoise_condition = torch.cat([time_feature, # [2B, 1, d_model]
                                            text_feature, # [2B, 1, d_model]
                                            point_feature, # [2B, 1, d_model]
                                            causal_condition[:,-1:]                        # [2B, 1, d_model]
                                      ], dim=-1).reshape(-1, 4, self.d_model) # [2B, 4, d_model]
                
                # condition = causal_condition[:,-1:]
                source = motion_input.reshape(-1,self.clip_size, self.d_input) # [2B, cs, d_model]
                
                noise_pred = self.denoiser.forward(src=source, condition=denoise_condition) # [2B, cs, d_model]
                
                # perform guidance
                if self.do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (
                        noise_pred_text - noise_pred_uncond)  # [B, cs, d_model]
                
                
                motion = self.denoise_scheduler.step(noise_pred.reshape(bs, 1, self.d_input * self.clip_size), t, motion,
                                                **extra_step_kwargs).prev_sample # [B, cs, d_model]
            sequence.append(motion.reshape(bs, 1, self.d_input * self.clip_size))
            
        sequence = torch.cat(sequence, dim=1).reshape(bs, self.max_ds_len, self.clip_size, self.d_input)
        
        return sequence.reshape(-1, self.clip_size * self.max_ds_len, self.d_input)


    def inference(self, text:list, point:Tensor, length:torch.Tensor):
        """ inference for diffusion
        Args:
            text (List[str] or str): text with []
            point: B, 1024
            lengths (list of int or tensor): [B,] # try to avoid use but tensor
        """
        if type(text) is str:
            text = [text]
        if type(length) is list:
            length = torch.tensor(length)
        elif type(length) is int:
            length = torch.tensor([length])
        
        if self.do_classifier_free_guidance:
            uncond_tokens = [""] * len(length)
            texts = text
            uncond_tokens.extend(texts)
            texts = uncond_tokens
        
        else:
            texts = text
            
                    
        with torch.no_grad():
            motion = self.diffusion_reverse(text=texts, point=point, length=length)
        
        return motion
    
    def configure_optimizers(self):
        return torch.optim.AdamW(params=self.parameters(),
                                 lr=self.cfg.ardiff.train.lr)