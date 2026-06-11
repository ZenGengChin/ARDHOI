import inspect

import numpy as np
import torch
from diffusers import (DDIMScheduler, DDPMScheduler,
                       DPMSolverMultistepScheduler, DPMSolverSDEScheduler)
from lightning import LightningModule
from omegaconf import OmegaConf
from src.model.fmamba.momba import MambaDenoiser, MambaMAE
import os
from src.eval.metrics.t2m_metrics import HOIT2MMetrics
from src.eval.model.thor_encoder import MotionTextMatchTHORLit
from src.eval.model.movement_encoder import MovementAutoEncoderLit

class diffusion(LightningModule):
    """ Diffusion class which embed different nn.Module to it.
    """
    def __init__(self, cfg:OmegaConf) -> None:
        super().__init__()
        
        self.cfg = cfg
        self.downsample = cfg.diffusion.downsample
        
        self.max_motion_len = cfg.data.max_motion_len
        self.max_ds_len = int(self.max_motion_len * self.downsample)
        
        self.d_input = cfg.diffusion.d_input
    
        '''For scheduler'''
        self.noise_scheduler = DDPMScheduler(
                num_train_timesteps=cfg.diffusion.noise_scheduler.num_train_timesteps,
                beta_start=cfg.diffusion.noise_scheduler.beta_start,
                beta_end=cfg.diffusion.noise_scheduler.beta_end,
                beta_schedule=cfg.diffusion.noise_scheduler.beta_schedule,
                clip_sample=cfg.diffusion.noise_scheduler.clip_sample
            )
        
        if cfg.diffusion.denoise_scheduler == 'DDIM':
            self.denoise_scheduler = DDIMScheduler(
                num_train_timesteps=cfg.diffusion.noise_scheduler.num_train_timesteps,
                beta_start=cfg.diffusion.noise_scheduler.beta_start,
                beta_end=cfg.diffusion.noise_scheduler.beta_end,
                beta_schedule=cfg.diffusion.noise_scheduler.beta_schedule,
                clip_sample=cfg.diffusion.noise_scheduler.clip_sample,
                set_alpha_to_one=cfg.diffusion.noise_scheduler.set_alpha_to_one,
                steps_offset=cfg.diffusion.noise_scheduler.steps_offset
            )
        else:
            raise NotImplementedError
        
        self.guidance_scale = cfg.diffusion.guidance_scale
        self.empty_ratio = cfg.diffusion.empty_ratio
        self.do_classifier_free_guidance = self.guidance_scale > 1.0
        
        self.denoise_loss = torch.nn.MSELoss()
        
        
        ''' Denoiser '''
        self.denoiser = globals()[cfg.diffusion.back_bone](cfg)
        
        ''' Refiner '''
        self.refiner = MambaMAE(cfg=cfg)
        for p in self.refiner.parameters():
            p.requires_grad = False
        
        ''' Evaluator '''
        self.metrics = HOIT2MMetrics()
        self.evaluator = MotionTextMatchTHORLit.load_from_checkpoint(
            checkpoint_path=os.path.join('ckpt', self.motiontextmatch.name, 'best.ckpt'),
            cfg=cfg
        )
        for p in self.evaluator.parameters():
            p.requires_grad = False
        
    def training_step(self, batch):
        motion, text, length = batch['motion'], batch['text'], batch['length']
        motion = motion[:,::int(1/self.downsample)]
        text = ["" if np.random.rand(1) < self.empty_ratio else i for i in text]
        bs = motion.shape[0]
        
        noise = torch.randn_like(motion)
        
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bs, ),
            device=motion.device).long()
        
        noisy_feature = self.noise_scheduler.add_noise(motion.clone(), noise, timesteps)
        
        
        noise_pred = self.denoiser.forward(
            motion = noisy_feature,
            text = text,
            length = length,
            time = timesteps 
        )
        
        # return {'noise': noise, 'noise_pred': noise_pred}
        
        denoise_loss = self.denoise_loss.forward(noise, noise_pred)
        self.log('train/loss',  denoise_loss, 
                 on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        
        return denoise_loss
        
    def validation_step(self, batch):
        motion, text, length = batch['motion'], batch['text'], batch['length']
        motion = motion[:,::int(1/self.downsample)]
        text = ["" if np.random.rand(1) < self.empty_ratio else i for i in text]
        bs = motion.shape[0]
        
        noise = torch.randn_like(motion)
        
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bs, ),
            device=motion.device).long()
        
        noisy_feature = self.noise_scheduler.add_noise(motion.clone(), noise, timesteps)
        
        
        noise_pred = self.denoiser.forward(
            motion = noisy_feature,
            text = text,
            length = length,
            time = timesteps 
        )
        
        # return {'noise': noise, 'noise_pred': noise_pred}
        
        denoise_loss = self.denoise_loss.forward(noise, noise_pred)
        self.log('valid/loss',  denoise_loss, 
                 on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        
        
        motion_gen = self.inference(text=text, length=length)
        
        
        gt_motion_embedding, text_embedding = self.evaluator.encode(
            motion=batch['motion'],
            text=batch['text'],
            length=batch['length']
        )

        gen_motion_embedding, _ = self.evaluator.encode(
            motion=motion_gen,
            text=batch['text'],
            length=batch['length']
        )
        
        self.metrics.update(
            text_embeddings=text_embedding,
            recmotion_embeddings=gen_motion_embedding,
            gtmotion_embeddings=gt_motion_embedding,
            lengths=length
        )

        
    def diffusion_reverse(self,text, length:torch.Tensor):
        bs = len(text)
        if self.do_classifier_free_guidance:
            bs = bs // 2
    
        motion = torch.randn(
            (bs, self.max_ds_len, self.d_input), dtype=torch.float).to(length.shape)
        
        motion = motion * self.denoise_scheduler.init_noise_sigma
        
        self.denoise_scheduler.set_timesteps(self.cfg.noise_scheduler.num_inference_timesteps)
        
        timesteps = self.denoise_scheduler.timesteps.to(length.device)

        extra_step_kwargs = {}
        if "eta" in set(inspect.signature(self.denoise_scheduler.step).parameters.keys()):
            extra_step_kwargs["eta"] = self.cfg.noise_scheduler.eta

        for i, t in enumerate(timesteps):
            # expand the latents if we are doing classifier free guidance
            feature_input = (torch.cat([motion] * 2, dim=0) 
                             if self.do_classifier_free_guidance else motion)
            noise_pred = self.denoiser(
                motion= feature_input,
                text=text,
                length = length,
                time=t.unsqueeze(0), # 0-d tensor to 1-d
            )
            # perform guidance
            if self.do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + self.guidance_scale * (
                    noise_pred_text - noise_pred_uncond)

            motion = self.denoise_scheduler.step(noise_pred, t, motion,
                                              **extra_step_kwargs).prev_sample
        
        return motion


    def inference(self, text:list, length:torch.Tensor):
        """ inference for diffusion
        Args:
            text (List[str] or str): text with []
            lengths (list of int or tensor): [B,] # try to avoid use but tensor
        """
        if type(text) == str:
            text = [text]
        
        if type(length) == list:
            length = torch.tensor(length)
        elif type(length) == int:
            length = torch.tensor([length])
        
        if self.do_classifier_free_guidance:
            uncond_tokens = [""] * len(length)
            texts = text
            uncond_tokens.extend(texts)
            texts = uncond_tokens
        
        with torch.no_grad():
            motion = self.diffusion_reverse(text=text, length=length)
        
        motion_expand = torch.zeros((len(text), self.max_motion_len, self.d_input))
        motion_expand[:,::int(1/self.downsample),:] = motion
        
        motion = self.refiner.forward(motion=motion_expand, length=length)
        
        return motion
    
    def on_validation_batch_end(self):
        eval_result = self.metrics.compute()
        for key in eval_result.keys():
            self.log('val/' + key, eval_result[key],
                     on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)