import os

import torch
from lightning import Trainer
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import OmegaConf
# from src.dataloader.hoidataset.base.OMOMODataset import OMOMO, omomo_collate_fn
from src.dataloader.hoidataset.base.OMOMO import OMOMO, omomo_fn


# from src.model.fmamba.fmamba_vae import motion_vae_mamba
from src.model.klvae.hoivae import HOIVAE
from src.utils.eval_utils.model_checkpoint import ModelCheckpoint
from torch.utils.data import DataLoader

cfg_path = 'cfg/diffusion/ardiff_omomo.yaml'
cfg = OmegaConf.load(cfg_path)
from torch.utils.data import ConcatDataset
# check loaded checkpoint



name = cfg.VAE.name

if not os.path.exists(os.path.join('ckpt', name)):
    os.makedirs(os.path.join('ckpt', name), exist_ok=True)

if not os.path.exists(os.path.join('ckpt', name, name+'.yaml')):
    OmegaConf.save(cfg, open(os.path.join('ckpt', name, name+'.yaml'), 'w'))

else:
    cfg = OmegaConf.load(os.path.join('ckpt', name, name+'.yaml'))


save_best_validation = ModelCheckpoint(
    monitor='val/rec_loss', filename='best', dirpath=os.path.join('./ckpt', cfg.VAE.name),
    save_top_k=1, mode='min', enable_version_counter=False
)


if os.path.exists(os.path.join('ckpt', cfg.VAE.name, 'best.ckpt')):
    model = HOIVAE.load_from_checkpoint(
        checkpoint_path=os.path.join('ckpt', cfg.VAE.name, 'best.ckpt'),
        cfg = cfg)
else:
    model = HOIVAE(cfg=cfg)


training_set = OMOMO(split='train', augmentation=False, canonic=True, max_len=240)

test_set = OMOMO(split='test', augmentation=False, canonic=True, max_len=240)

cfg = cfg.VAE
trainer = Trainer(default_root_dir=os.path.join('./ckpt', cfg.name),
                    enable_checkpointing=True,
                    log_every_n_steps=100,
                    enable_progress_bar=True,
                    max_epochs=cfg.train.epoch,
                    accelerator='gpu',
                    callbacks=[save_best_validation],
                    # accumulate_grad_batches=1,
                    strategy='ddp_find_unused_parameters_true')



training_loader = DataLoader(dataset=training_set, batch_size=cfg.train.batch_size,
                             shuffle=True, drop_last=True,
                             collate_fn=omomo_fn,
                             num_workers=19)


valid_loader = DataLoader(dataset=test_set, batch_size=cfg.train.batch_size,
                             shuffle=True, drop_last=True, 
                             collate_fn=omomo_fn,
                             num_workers=8)

trainer.fit(model=model, 
            train_dataloaders=training_loader,
            val_dataloaders=valid_loader)


print(save_best_validation.best_model_path)
print(save_best_validation.best_model_score)
print(save_best_validation.file_exists(save_best_validation.best_model_path, trainer=trainer))


