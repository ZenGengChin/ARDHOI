import os

import torch
from lightning import Trainer
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import OmegaConf
# from src.dataloader.hoidataset.base.OMOMODataset import OMOMO, omomo_collate_fn
from src.dataloader.hoidataset.base.OMOMO import OMOMO, omomo_fn


# from src.model.fmamba.fmamba_vae import motion_vae_mamba
# from src.model.klvae.klvae import KFUVAE
from src.model.diffusion.latent import latent_diffusion
from src.utils.eval_utils.model_checkpoint import ModelCheckpoint
from torch.utils.data import DataLoader

cfg_path = 'cfg/diffusion/ardiff_omomo.yaml'
cfg = OmegaConf.load(cfg_path)

import sys
args = sys.argv[1:]
if args:
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args))

from torch.utils.data import ConcatDataset
# check loaded checkpoint
os.environ["TOKENIZERS_PARALLELISM"] = "false"



name = cfg.ardiff.name

if not os.path.exists(os.path.join('ckpt', name)):
    os.makedirs(os.path.join('ckpt', name), exist_ok=True)

if not os.path.exists(os.path.join('ckpt', name, name+'.yaml')):
    OmegaConf.save(cfg, open(os.path.join('ckpt', name, name+'.yaml'), 'w'))

else:
    cfg = OmegaConf.load(os.path.join('ckpt', name, name+'.yaml'))


save_best_validation = ModelCheckpoint(
    monitor='eval/FID', filename='best', dirpath=os.path.join('./ckpt', cfg.ardiff.name),
    save_top_k=1, mode='min', enable_version_counter=False, save_last=True
)


if os.path.exists(os.path.join('ckpt', cfg.ardiff.name, 'last.ckpt')):
    model = latent_diffusion.load_from_checkpoint(
        checkpoint_path=os.path.join('ckpt', cfg.ardiff.name, 'last.ckpt'),
        cfg = cfg)
else:
    model = latent_diffusion(cfg=cfg)


training_set = OMOMO(split='train', augmentation=False, canonic=True,
                     max_len=cfg.data.max_len, clip_size=cfg.ardiff.clip_size)

test_set = OMOMO(split='test', augmentation=False, canonic=True,
                 max_len=cfg.data.max_len, clip_size=cfg.ardiff.clip_size)

cfg = cfg.ardiff
trainer = Trainer(default_root_dir=os.path.join('./ckpt', cfg.name),
                    enable_checkpointing=True,
                    log_every_n_steps=100,
                    enable_progress_bar=True,
                    max_epochs=cfg.train.epoch,
                    accelerator='gpu',
                    callbacks=[save_best_validation],
                    check_val_every_n_epoch=20
    )
                    # accumulate_grad_batches=1,
                    #strategy='ddp_find_unused_parameters_true')


# hmlsmpl_set = HumanML3DSMPL(augmentation=True)
# training_set = ConcatDataset([hmlsmpl_set, training_set])

training_loader = DataLoader(dataset=training_set, batch_size=cfg.train.batch_size,
                             shuffle=True, drop_last=True,
                             collate_fn=omomo_fn,
                             num_workers=8)


valid_loader = DataLoader(dataset=test_set, batch_size=cfg.train.batch_size,
                             shuffle=True, drop_last=True, 
                             collate_fn=omomo_fn,
                             num_workers=1)

trainer.fit(model=model, 
            train_dataloaders=training_loader,
            val_dataloaders=valid_loader)


print(save_best_validation.best_model_path)
print(save_best_validation.best_model_score)
print(save_best_validation.file_exists(save_best_validation.best_model_path, trainer=trainer))


