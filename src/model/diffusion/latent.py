import inspect
import os

import numpy as np
import torch
from diffusers import (DDIMScheduler, DDPMScheduler)
from lightning import LightningModule
from omegaconf import OmegaConf
from src.eval.metrics.t2m_metrics import HOIT2MMetrics
from src.eval.model.movement_encoder import MovementAutoEncoderLit
from src.eval.model.thor_encoder import MotionTextMatchTHORLit
from src.model.fmamba.momba import MambaDenoiser, MambaMAE
from src.model.klvae.hoivae import HOIVAE
from src.model.backbone.mlp import MLPDenoiser
from src.model.fmamba.momba import Momba
from src.utils.model_utils.embeddings import (PositionalEncoding,
                                              TimestepEmbedding, Timesteps)
from torch import Tensor, nn
from transformers import CLIPModel, CLIPProcessor


class latent_diffusion(LightningModule):
    """ Diffusion class which embed different nn.Module to it.
    """
    def __init__(self, cfg:OmegaConf) -> None:
        super().__init__()
        
        self.cfg = cfg
        
        self.max_motion_len = cfg.data.max_motion_len
        self.max_ds_len = self.max_motion_len // self.cfg.ardiff.clip_size
        
        self.d_model = cfg.ardiff.d_model
        self.d_input = cfg.ardiff.d_input
        
        '''arnet'''
        if hasattr(cfg.ardiff, 'arnet') and cfg.ardiff.arnet == 'Mamba':
            self.arnet = Momba(cfg=self.cfg, nlayer=cfg.ardiff.nlayer)
        else:
            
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
        
        
        self.denoiser = MLPDenoiser(d_model=self.d_model,
                                    d_input=self.d_model,
                                    d_ffn=cfg.ardiff.denoiser.d_ffn,
                                    nlayer=cfg.ardiff.denoiser.nlayer)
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
        
        '''Timestep Embedding'''
        self.time_proj = Timesteps(self.d_model,False,0)
        self.time_embedding = TimestepEmbedding(self.d_model,
                                                self.d_model).to(self.device)
        
        ''' Pointnet project '''
        self.point_proj = nn.Linear(cfg.pointnet.d_point, self.d_model)
        
        ''' VAE '''
        self.vae = HOIVAE.load_from_checkpoint(
            checkpoint_path=os.path.join('ckpt', self.cfg.VAE.name, 'best.ckpt'),
            cfg = OmegaConf.load(os.path.join('ckpt', self.cfg.VAE.name, self.cfg.VAE.name + '.yaml'))
        )
        
        for p in self.vae.parameters():
            p.requires_grad = False
        
        ''' Evaluator '''
        self.evaluator = HOIT2MMetrics(diversity_times=30)
        self.motion_text_matcher = MotionTextMatchTHORLit.load_from_checkpoint(
            checkpoint_path='ckpt/' + cfg.motiontextmatch.name + '/best.ckpt',
            cfg = cfg
        )
        
        for p in self.motion_text_matcher.parameters():
            p.requires_grad = False



    def forward(self, motion: Tensor, text:list, point:Tensor):
        """
        Args:
            motion (Tensor): [B, L, d_input]
            text (list): list[]
            point (Tensor): [B, 1024]

        Returns:
            _type_: _description_
        """
        
        B, L, E = motion.shape
        point_feature = point.unsqueeze(1) # [B, 1, 1024]
        point_feature = self.point_proj.forward(point_feature) # [B, 1, E]
        mtokens = self.vae.encode(motion=motion, point=point)[1] / 5.0 # [B, self.max_ds_len, E]    
        ''' Encode Point'''

        
        '''Encode text'''
        tokens = self.tokenizer(text, return_tensors='pt',padding=True,
                                truncation=True).to(motion.device)
        
        text_feature = self.text_encoder.get_text_features(**tokens).unsqueeze(1) # [B, 1, 768]
        text_feature = self.text_proj.forward(text_feature) # [B, 1, E]
        
        '''Time embedding'''
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (B, self.max_ds_len),
            device=motion.device).long()
        
        time_feature = self.time_embedding(
            self.time_proj(timesteps.reshape(-1,))
            ).reshape(B, self.max_ds_len, -1) # [B, n, E]
        
        input_feature = torch.cat([
            text_feature, point_feature, mtokens[:,:-1]
        ], dim=1) # [B, 1 + n, d_model]
        
        if self.cfg.ardiff.arnet == 'Transformer':
            input_feature = self.pe.forward(input_feature)
        
            causal_mask = torch.triu(torch.ones(input_feature.shape[1], 
                                                input_feature.shape[1], 
                                                dtype=torch.bool,
                                                device=motion.device), diagonal=1)
                
            causal_condition = self.arnet.forward(src=input_feature, 
                                                mask=causal_mask,
                                                is_causal=True) # [B, n+1, E]
        
        elif self.cfg.ardiff.arnet == 'Mamba':
            causal_condition = self.arnet.forward(x=input_feature) # [B, n+1, E]
        
            
        causal_condition[:,1:,:] = causal_condition[:,1:,:] + time_feature
        
        
        noise = torch.randn(B, self.max_ds_len, self.d_model).to(motion.device)
        noisy_feature = self.noise_scheduler.add_noise(mtokens.clone().reshape(B*self.max_ds_len, -1),
                                                       noise.reshape(-1, self.d_model),
                                                       timesteps.reshape(-1,))
        
        noisy_feature = noisy_feature.reshape(B, self.max_ds_len, self.d_model)

        denoiser_input = torch.cat([noisy_feature, causal_condition[:,1:]], dim=-1) # [B, n, d_input + d_model]

        noise_pred = self.denoiser.forward(x=denoiser_input)
        
        noise = noise.reshape(B, self.max_ds_len, self.d_model)
        
        if self.prediction == 'sample':
            noise = mtokens
        
        noise_pred = noise_pred.reshape(B, self.max_ds_len, self.d_model) # [B, l, dmodel]
        
        return noise, noise_pred            
            

        
    def training_step(self, batch):
        motion = batch['motion'][:,:,:self.d_input]

        text = batch['text']
        text = ["" if np.random.rand(1) < self.empty_ratio else i for i in text]
        point_feature = batch['point_feature']
        
        noise, noise_pred = self.forward(motion, text, point_feature)
        
        loss = self.denoise_loss.forward(noise, noise_pred)
        self.log('train/diff_loss', loss, prog_bar=True)
        return loss
        
    def validation_step(self, batch):

        motion = batch['motion'][:,:,:self.d_input]

        text = batch['text']
        text = ["" if np.random.rand(1) < self.empty_ratio else i for i in text]
        point_feature = batch['point_feature']
        length = batch['length']

        # diffusion loss
        noise, noise_pred = self.forward(motion, text, point_feature)
        loss = self.denoise_loss.forward(noise, noise_pred)
        self.log('val/diff_loss', loss, prog_bar=True)

        ''' evaluator '''

        motion_embedding_gt, text_embedding = self.motion_text_matcher.encode(
            motion=motion,
            text=batch['text'],
            length=length
        )

        motion_embedding_gt = motion_embedding_gt.detach().cpu()
        text_embedding = text_embedding.detach().cpu()

        repeat_times = 10

        gen_embeddings_all = []

        for _ in range(repeat_times):
            motion_gen = self.inference(
                text=batch['text'],
                point=point_feature,
                length=length
            )

            motion_embedding_gen, _ = self.motion_text_matcher.encode(
                motion=motion_gen,
                text=batch['text'],
                length=length
            )

            gen_embeddings_all.append(motion_embedding_gen.detach().cpu())

        motion_embedding_gen = torch.cat(gen_embeddings_all, dim=0)

        motion_embedding_gt = motion_embedding_gt.repeat(repeat_times, 1)
        text_embedding = text_embedding.repeat(repeat_times, 1)

        lengths_repeat = (
            length.detach()
            .cpu()
            .long()
            .repeat(repeat_times)
            .numpy()
            .tolist()
        )

        self.evaluator.update(
            text_embeddings=text_embedding.float(),
            recmotion_embeddings=motion_embedding_gen,
            gtmotion_embeddings=motion_embedding_gt,
            lengths=lengths_repeat
        )
        
    def test_step(self, batch, batch_idx):
        motion = batch['motion'][:,:,:self.d_input]

        text = batch['text']
        text = ["" if np.random.rand(1) < self.empty_ratio else i for i in text]
        point_feature = batch['point_feature']
        length = batch['length']

        # diffusion loss
        noise, noise_pred = self.forward(motion, text, point_feature)
        loss = self.denoise_loss.forward(noise, noise_pred)
        self.log('val/diff_loss', loss, prog_bar=True)

        ''' evaluator '''

        motion_embedding_gt, text_embedding = self.motion_text_matcher.encode(
            motion=motion,
            text=batch['text'],
            length=length
        )

        motion_embedding_gt = motion_embedding_gt.detach().cpu()
        text_embedding = text_embedding.detach().cpu()

        repeat_times = 20

        gen_embeddings_all = []

        for _ in range(repeat_times):
            motion_gen = self.inference(
                text=batch['text'],
                point=point_feature,
                length=length
            )

            motion_embedding_gen, _ = self.motion_text_matcher.encode(
                motion=motion_gen,
                text=batch['text'],
                length=length
            )

            gen_embeddings_all.append(motion_embedding_gen.detach().cpu())

        motion_embedding_gen = torch.cat(gen_embeddings_all, dim=0)

        motion_embedding_gt = motion_embedding_gt.repeat(repeat_times, 1)
        text_embedding = text_embedding.repeat(repeat_times, 1)

        lengths_repeat = (
            length.detach()
            .cpu()
            .long()
            .repeat(repeat_times)
            .numpy()
            .tolist()
        )

        self.evaluator.update(
            text_embeddings=text_embedding.float(),
            recmotion_embeddings=motion_embedding_gen,
            gtmotion_embeddings=motion_embedding_gt,
            lengths=lengths_repeat
        )
    
    def on_test_epoch_end(self):
        result_dict = self.evaluator.compute()
        current_epoch = self.current_epoch
        # self.log('eval/FID', result_dict['FID'])
        # self.log('eval/rp-top1', result_dict['R_precision_top_1'])
        # self.log('eval/rp-top2', result_dict['R_precision_top_2'])
        # self.log('eval/rp-top3', result_dict['R_precision_top_3'])
        # self.log('eval/multimodal_distance', result_dict['Matching_score'])
        
        for key in result_dict.keys():
            self.log('eval/' + key, result_dict[key])
        
        print('==========', self.cfg.ardiff.name, current_epoch, '===========')
        print('fid', result_dict['FID'])
        print('rp-top1', result_dict['R_precision_top_1'])
        print('rp-top2', result_dict['R_precision_top_2'])
        print('rp-top3', result_dict['R_precision_top_3'])
        print('multimodal_distance', result_dict['Matching_score'])
        
        # self.log('eval/Diversity', result_dict['Diversity'])
        del self.evaluator
        self.evaluator = HOIT2MMetrics(diversity_times=30)
        return result_dict
                    

    def on_validation_epoch_end(self) -> None:
        if self.current_epoch == 0:
            return
        result_dict = self.evaluator.compute()
        current_epoch = self.current_epoch
        # self.log('eval/FID', result_dict['FID'])
        # self.log('eval/rp-top1', result_dict['R_precision_top_1'])
        # self.log('eval/rp-top2', result_dict['R_precision_top_2'])
        # self.log('eval/rp-top3', result_dict['R_precision_top_3'])
        # self.log('eval/multimodal_distance', result_dict['Matching_score'])
        
        for key in result_dict.keys():
            self.log('eval/' + key, result_dict[key])
        
        print('==========', self.cfg.ardiff.name, current_epoch, '===========')
        print('fid', result_dict['FID'])
        print('rp-top1', result_dict['R_precision_top_1'])
        print('rp-top2', result_dict['R_precision_top_2'])
        print('rp-top3', result_dict['R_precision_top_3'])
        print('multimodal_distance', result_dict['Matching_score'])
        
        # self.log('eval/Diversity', result_dict['Diversity'])
        del self.evaluator
        self.evaluator = HOIT2MMetrics(diversity_times=30)
        return result_dict
        
        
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
                if self.cfg.ardiff.arnet == 'Mamba':
                    causal_condition = self.arnet.forward(condition_tokens)
                else:
                    causal_condition = self.arnet.forward(src=self.pe(condition_tokens)) # [2B, 2+i,E]
            else:
                if self.do_classifier_free_guidance:
                    causal_condition = torch.cat(
                        [condition_tokens, torch.cat([(torch.cat(sequence, dim=1))]*2) ], dim=1
                    )
                else:
                    causal_condition = torch.cat(
                        [condition_tokens, (torch.cat(sequence, dim=1))], dim=1
                    )
                if self.cfg.ardiff.arnet == 'Mamba':
                    causal_condition = self.arnet.forward(causal_condition)
                else:
                    causal_condition = self.arnet.forward(src=self.pe(causal_condition)) # [2B, 2+i,E]
                
            motion = torch.randn(bs, 1, self.d_model).to(length.device) # tokens [b, 1, 1d_model]

            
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
                                if self.do_classifier_free_guidance else motion)
                

                
                condition = causal_condition[:,-1:,:] + time_feature
                denoiser_input = torch.cat([motion_input, condition], dim=-1)
                
                noise_pred = self.denoiser(denoiser_input)
                
                # perform guidance
                if self.do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (
                        noise_pred_text - noise_pred_uncond)
                
                
                motion = self.denoise_scheduler.step(noise_pred, t, motion,
                                                **extra_step_kwargs).prev_sample
            sequence.append(motion)
            
        sequence = torch.cat(sequence, dim=1).reshape(bs, self.max_ds_len, self.d_model)
        
        sequence = self.vae.decode(sequence * 5.0)
        
        return sequence


    def inference(self, text:list, point:Tensor, length:torch.Tensor):
        """ inference for diffusion
        Args:
            text (List[str] or str): text with []
            point: B, 1024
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
        
        else:
            texts = text
            
                    
        with torch.no_grad():
            motion = self.diffusion_reverse(text=texts, point=point, length=length)
        
        return motion
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(params=self.parameters(),
                                 lr=self.cfg.ardiff.train.lr)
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
    
    
    def initial_inference(self, text:list, point:Tensor, motion:Tensor):
        """ inference for diffusion
        Args:
            text (List[str] or str): text with []
            point: B, 1024
            motion tensor with at least [self.clip_size]
        """
        if type(text) == str:
            text = [text]
        
        if self.do_classifier_free_guidance:
            uncond_tokens = [""] * len(text)
            texts = text
            uncond_tokens.extend(texts)
            texts = uncond_tokens
        
        else:
            texts = text
            
                    
        with torch.no_grad():
            motion = self.initial_reverse(text=texts, point=point, motion=motion)
        
        return motion


    def initial_reverse(self,text, point, motion):
        '''
        text: List[str]
        point: [B, 1024]
        motion: [B, cs, d_input]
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
                                truncation=True).to(point.device)
        
        text_feature = self.text_encoder.get_text_features(**tokens).unsqueeze(1) # [2B, 1, 768]
        text_feature = self.text_proj.forward(text_feature) # [2B, 1, E]    
        
        condition_tokens = torch.cat([text_feature, point_feature], dim=1)
        
        initial_token = motion[:,:self.cfg.ardiff.clip_size,:self.d_input].reshape(bs, 1, -1)
        initial_token = self.vae.encode(motion=initial_token, 
                                        point=point[0:point.shape[0]//2].squeeze(1))[0] / 5.0
        
        sequence = [initial_token]
        
        
        self.denoise_scheduler.set_timesteps(
            self.cfg.noise_scheduler.num_inference_timesteps)
            
        for i in range(1, self.max_ds_len):
            if i == 0:
                if self.cfg.ardiff.arnet == 'Mamba':
                    causal_condition = self.arnet.forward(condition_tokens)
                else:
                    causal_condition = self.arnet.forward(src=self.pe(condition_tokens)) # [2B, 2+i,E]
            else:
                if self.do_classifier_free_guidance:
                    causal_condition = torch.cat(
                        [condition_tokens, torch.cat([(torch.cat(sequence, dim=1))]*2) ], dim=1
                    )
                else:
                    causal_condition = torch.cat(
                        [condition_tokens, (torch.cat(sequence, dim=1))], dim=1
                    )
                if self.cfg.ardiff.arnet == 'Mamba':
                    causal_condition = self.arnet.forward(causal_condition)
                else:
                    causal_condition = self.arnet.forward(src=self.pe(causal_condition)) # [2B, 2+i,E]
                
            motion = torch.randn(bs, 1, self.d_model).to(point.device) # tokens [b, 1, 1d_model]

            
            timesteps = self.denoise_scheduler.timesteps.to(point.device)
            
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
                                if self.do_classifier_free_guidance else motion)
                

                
                condition = causal_condition[:,-1:,:] + time_feature
                denoiser_input = torch.cat([motion_input, condition], dim=-1)
                
                noise_pred = self.denoiser(denoiser_input)
                
                # perform guidance
                if self.do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (
                        noise_pred_text - noise_pred_uncond)
                
                
                motion = self.denoise_scheduler.step(noise_pred, t, motion,
                                                **extra_step_kwargs).prev_sample
            sequence.append(motion)
        
        sequence = torch.cat(sequence, dim=1).reshape(bs, self.max_ds_len, self.d_model)
        
        sequence = self.vae.decode(sequence * 5.0)
        
        return sequence