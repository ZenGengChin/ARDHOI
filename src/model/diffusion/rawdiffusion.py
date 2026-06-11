import torch

from torch import nn, Tensor
from diffusers import (DDIMScheduler, DDPMScheduler,
                       DPMSolverMultistepScheduler, DPMSolverSDEScheduler)
from torch.nn.functional import mse_loss

from lightning import LightningModule
from src.model.fmamba.momba import MambaDenoiser, MambaMAE
from omegaconf import OmegaConf
from src.model.backbone.mlp import MLPDenoiser
from src.model.backbone.mlp import CAMLPDenoiser
from src.model.backbone.transformer import SkipTransformerEncoder

from transformers import CLIPModel, CLIPProcessor
from src.utils.model_utils.embeddings import Timesteps, TimestepEmbedding, PositionalEncoding
import numpy as np
import inspect

from src.eval.metrics.t2m_metrics import HOIT2MMetrics
from src.eval.model.thor_encoder import MotionTextMatchTHORLit
from src.eval.model.movement_encoder import MovementAutoEncoderLit

from src.utils.motion_utils.motionunify import recover_from_ric
from src.model.constraints.hoi_constraint import HOILoss

class ardiffusion(LightningModule):
    """ This is the modified version of ardiff, which works but requires 
        large MLP to work.
    """
    def __init__(self, cfg:OmegaConf) -> None:
        super().__init__()
        
        self.cfg = cfg
        
        self.max_len = cfg.data.max_len
                
        self.d_model = cfg.ardiff.d_model
        self.d_input = cfg.ardiff.d_input
        
        self.trmlayer = nn.TransformerEncoderLayer(
            d_model=cfg.trm_config.d_model,
            nhead=cfg.trm_config.nhead,
            dim_feedforward=cfg.trm_config.d_ffn,
            dropout=cfg.trm_config.dropout,
            batch_first=True
        )
        
        if not hasattr(cfg.ardiff.denoiser, 'skip'):
            self.denoiser = nn.TransformerEncoder(
                encoder_layer=self.trmlayer,
                num_layers=cfg.ardiff.nlayer
            )
        elif cfg.ardiff.denoiser.skip == False:
            self.denoiser = nn.TransformerEncoder(
                encoder_layer=self.trmlayer,
                num_layers=cfg.ardiff.nlayer
            )
        elif cfg.ardiff.denoiser.skip == True:
            self.denoiser = SkipTransformerEncoder(
                d_model=self.d_model,
                encoder_layer=self.trmlayer,
                num_layers=cfg.ardiff.nlayer
            )
        '''Prediction type'''
        if not hasattr(cfg.ardiff, 'prediction'):
            self.prediction = 'epsilon'
        else:
            self.prediction = cfg.ardiff.prediction
        
        self.pe = PositionalEncoding(d_model=self.d_model,max_seq_len=self.max_len*2)
        

        
        self.in_proj = nn.Linear(self.d_input, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_input)
        
        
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
        
        '''Timestep Embedding'''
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
                      point_feature: Tensor,
                      length: Tensor):
        
        B, L, E = motion.shape
        
        
        text = ["" if np.random.rand(1) < self.empty_ratio else i for i in text]
        
        ''' Encode Point'''
        point_feature = point_feature.unsqueeze(1) # [B, 1, 1024]
        point_feature = self.point_proj.forward(point_feature) # [B, 1, E]
        
        '''Encode text'''
        tokens = self.tokenizer(text, return_tensors='pt',padding=True,
                                truncation=True).to(motion.device)
        
        text_feature = self.text_encoder.get_text_features(**tokens).unsqueeze(1) # [B, 1, 768]
        text_feature = self.text_proj.forward(text_feature) # [B, 1, E]
        
        '''Time embedding'''
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (B,),
            device=motion.device).long()
        
        time_feature = self.time_embedding(
            self.time_proj(timesteps.reshape(-1,))
            ).reshape(B, 1, -1) # [B, n, E]
        
        
        
        noise = torch.randn(B, self.max_len, self.d_input).to(motion.device)
        noisy_feature = self.noise_scheduler.add_noise(motion,
                                                       noise,
                                                       timesteps.reshape(-1,))
        
        
        
        input_feature = torch.cat([
            text_feature, point_feature, time_feature, self.in_proj.forward(noisy_feature)
        ], dim=1) # [B, 1 + n, d_model]
        
        input_feature = self.pe.forward(input_feature)
        
        length_mask = self.get_length_mask(length=length) # [B, L]
        full_mask = torch.zeros((B, 3), device=length_mask.device).bool()
        full_mask = torch.cat([full_mask, length_mask], dim=1)
        
                
        noise_pred = self.denoiser.forward(src=input_feature,
                                           src_key_padding_mask=full_mask)[:,3:,:] # [B, n, E]
        noise_pred = self.out_proj.forward(noise_pred)
        
        return noise, noise_pred
        
        
    def training_step(self, batch):
        motion = batch['motion'][:,:,:self.d_input]
        text = batch['text']
        point_feature = batch['point_feature']
        length = batch['length']
        point_cloud = batch['point_cloud']
        
        noise, noise_pred = self.forward(motion=motion, text=text, point_feature=point_feature,
                                        length=length)    
        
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
            loss = x0_loss + constraint_losses['constraint_loss']
            for loss_type in constraint_losses.keys():
                self.log('train/'+loss_type, constraint_losses[loss_type], prog_bar=True)
            self.log('train/diff_rec_loss', x0_loss, prog_bar=True)
            self.log('train/diff_loss', loss, prog_bar=True)
        return loss
    
    def validation_step(self, batch):
        motion = batch['motion'][:,:,:self.d_input]
        text = batch['text']
        point_feature = batch['point_feature']
        length = batch['length']
        point_cloud = batch['point_cloud']
        
        noise, noise_pred = self.forward(motion=motion, text=text, point_feature=point_feature,
                                        length=length)    
        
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
            loss = x0_loss + constraint_losses['constraint_loss']
            for loss_type in constraint_losses.keys():
                self.log('val/'+loss_type, constraint_losses[loss_type], prog_bar=True)
            self.log('val/diff_rec_loss', x0_loss, prog_bar=True)
            self.log('val/diff_loss', loss, prog_bar=True)
            
            
        ''' Update evaluator '''
        
        motion_gen = self.inference(
            text=text,
            point=point_feature,
            length=length
        )
        
        motion_embedding_gen, text_embedding = self.motion_text_matcher.encode(
            motion=motion_gen,
            text=text,
            length = length
        )
        motion_embedding, _ = self.motion_text_matcher.encode(
            motion=motion,
            text=text,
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
                    

    def on_validation_epoch_end(self) -> None:
        result_dict = self.evaluator.compute()
        self.log('eval/FID', result_dict['FID'])
        self.log('eval/rp-top1', result_dict['R_precision_top_1'])
        self.log('eval/rp-top2', result_dict['R_precision_top_2'])
        self.log('eval/rp-top3', result_dict['R_precision_top_3'])
        self.log('eval/multimodal_distance', result_dict['Matching_score'])
        # self.log('eval/Diversity', result_dict['Diversity'])
        del self.evaluator
        self.evaluator = HOIT2MMetrics(diversity_times=30)
        
        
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
        
        condition_tokens = torch.cat([text_feature, point_feature], dim=1) # [2B, 2,E]
                
        self.denoise_scheduler.set_timesteps(
            
        self.cfg.noise_scheduler.num_inference_timesteps)
        


        
        motion = torch.randn(bs, self.max_len, self.d_input).to(length.device)

        
        timesteps = self.denoise_scheduler.timesteps.to(length.device)
        
        extra_step_kwargs = {}
        if "eta" in set(inspect.signature(self.denoise_scheduler.step).parameters.keys()):
            extra_step_kwargs["eta"] = self.cfg.noise_scheduler.eta
            
        length = torch.cat([length]*2, dim=0) if self.do_classifier_free_guidance else length
        length_mask = self.get_length_mask(length=length) # [B, L]
        full_mask = torch.zeros((length_mask.shape[0], 3), device=length_mask.device).bool()
        full_mask = torch.cat([full_mask, length_mask], dim=1)
            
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
                            if self.do_classifier_free_guidance else motion)
            
            motion_input = self.in_proj(motion_input)
            
            denoiser_input = torch.cat([condition_tokens, time_feature, motion_input], dim=1)
            
            # condition = causal_condition[:,-1:]
            

            
            noise_pred = self.denoiser.forward(src=self.pe(denoiser_input),
                                               src_key_padding_mask=full_mask)[:,3:,:]
            noise_pred = self.out_proj.forward(noise_pred)
            
            # perform guidance
            if self.do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + self.guidance_scale * (
                    noise_pred_text - noise_pred_uncond)
            
            
            motion = self.denoise_scheduler.step(noise_pred, t, motion,
                                            **extra_step_kwargs).prev_sample
            
            
        return motion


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
        
        
    def get_length_mask(self, length:Tensor):
        L = self.max_len
        return torch.arange(L, device=length.device).unsqueeze(0) >= length.unsqueeze(1)