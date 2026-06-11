import torch
import torch.nn as nn
import numpy as np
import time
import math
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
# from networks.layers import *
import torch.nn.functional as F
from omegaconf import OmegaConf
import lightning as L

def init_weight(m):
    if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear) or isinstance(m, nn.ConvTranspose1d):
        nn.init.xavier_normal_(m.weight)
        # m.bias.data.fill_(0.01)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

class MovementConvEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MovementConvEncoder, self).__init__()
        self.main = nn.Sequential(
            nn.Conv1d(input_size, hidden_size, 4, 2, 1),
            nn.Dropout(0.2, inplace=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden_size, output_size, 4, 2, 1),
            nn.Dropout(0.2, inplace=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.out_net = nn.Linear(output_size, output_size)
        self.main.apply(init_weight)
        self.out_net.apply(init_weight)

    def forward(self, inputs):
        inputs = inputs.permute(0, 2, 1)
        outputs = self.main(inputs).permute(0, 2, 1)
        # print(outputs.shape)
        return self.out_net(outputs)


class MovementConvDecoder(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MovementConvDecoder, self).__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose1d(input_size, hidden_size, 4, 2, 1),
            # nn.Dropout(0.2, inplace=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(hidden_size, output_size, 4, 2, 1),
            # nn.Dropout(0.2, inplace=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.out_net = nn.Linear(output_size, output_size)

        self.main.apply(init_weight)
        self.out_net.apply(init_weight)

    def forward(self, inputs):
        inputs = inputs.permute(0, 2, 1)
        outputs = self.main(inputs).permute(0, 2, 1)
        return self.out_net(outputs)




class MovementAutoEncoderLit(L.LightningModule):
    def __init__(self, cfg:OmegaConf) -> None:
        """
        cfg should be cfg = cfg.movementencoder
        Args:
            cfg (OmegaConf): _description_
        """
        super().__init__()
        cfg = cfg.movementencoder
        self.cfg = cfg

        self.encoder = MovementConvEncoder(
            input_size = cfg.dim_pose,
            output_size = cfg.dim_movement_latent,
            hidden_size = cfg.dim_movement_enc_hidden
        )
        self.decoder = MovementConvDecoder(
            input_size = cfg.dim_movement_latent,
            output_size = cfg.dim_pose,
            hidden_size = cfg.dim_movement_dec_hidden
        )
        
        self.lambda_sparsity = cfg.train.lambda_sparsity
        self.lambda_smooth = cfg.train.lambda_smooth
        
        self.l1loss = torch.nn.L1Loss()
        
    def training_step(self, batch, batch_idx):
        motion = batch['motion'][:,:,:self.cfg.dim_pose]
                
        latent = self.encoder.forward(inputs=motion)
        motion_rec = self.decoder.forward(inputs=latent)
        
        loss_sparsity = torch.mean(torch.abs(latent))
        loss_smooth = self.l1loss(latent[:, 1:], latent[:, :-1])
        loss_rec = self.l1loss(motion_rec, motion)
        
        loss = loss_rec + self.lambda_smooth *  loss_smooth + self.lambda_sparsity * loss_sparsity
        
        self.log('loss_sparsity', loss_sparsity, on_step=True, on_epoch=True, prog_bar=True)
        self.log('loss_smooth', loss_smooth,  on_step=True, on_epoch=True, prog_bar=True)
        self.log('loss_rec', loss_rec,  on_step=True, on_epoch=True, prog_bar=True)
        self.log('loss_total', loss,  on_step=True, on_epoch=True, prog_bar=True)
        return loss
    
    
    def validation_step(self, batch, batch_idx):
        motion = batch['motion'][:,:,:self.cfg.dim_pose]
        latent = self.encoder.forward(inputs=motion)
        motion_rec = self.decoder.forward(inputs=latent)
        
        loss_sparsity = torch.mean(torch.abs(latent))
        loss_smooth = self.l1loss(latent[:, 1:], latent[:, :-1])
        loss_rec = self.l1loss(motion_rec, motion)
        
        loss = loss_rec + self.lambda_smooth *  loss_smooth + self.lambda_sparsity * loss_sparsity
        
        self.log('val_loss_sparsity', loss_sparsity)
        self.log('val_loss_smooth', loss_smooth)
        self.log('val_loss_rec', loss_rec)
        self.log('val_loss', loss)
        return loss
    
    
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), self.cfg.train.lr)
        return optimizer
    

    # def get_pretrained_encoder(self, path:str, is_frozen:bool=True):
    #     MovementAutoEncoderLit(cfg=self.ocfgcfg).load_from_checkpoint(path)
    #     if is_frozen:
    #         self.encoder.eval()
    #         for p in self.encoder.parameters():
    #             p.requires_grad = True
    #     return self.encoder