import os

import torch
from lightning import Trainer

from src.eval.metrics.t2m_evaluator import HOIT2MEvaluator
from src.dataloader.hoidataset.base.OMOMO import OMOMO, omomo_fn
from omegaconf import OmegaConf
from src.model.diffusion.latent import latent_diffusion

from torch.utils.data import DataLoader

cfg_path = 'cfg/diffusion/ardiff_omomo.yaml'
cfg = OmegaConf.load(cfg_path)



trainset = OMOMO(split='train', max_len=cfg.data.max_len, canonic=True, augmentation=False)
trainloader = DataLoader(dataset=trainset, batch_size=32, shuffle=True, drop_last=True,
                        collate_fn=omomo_fn)



model = latent_diffusion.load_from_checkpoint(f'ckpt/{cfg.ardiff.name}/last.ckpt', cfg=cfg, map_location='cuda')

CFG = cfg
cfg = cfg.ardiff
trainer = Trainer(default_root_dir=os.path.join('./ckpt', cfg.name),
                    enable_checkpointing=True,
                    log_every_n_steps=100,
                    enable_progress_bar=True,
                    max_epochs=cfg.train.epoch,
                    accelerator='cuda',
                    check_val_every_n_epoch=20
)


all_result = []
for rep in range(20):
    testset = OMOMO(split='test', max_len=CFG.data.max_len, canonic=True, augmentation=False)
    testloader = DataLoader(dataset=testset, batch_size=32, shuffle=True, drop_last=True,
                        collate_fn=omomo_fn)
    result = trainer.test(model, testloader)[0]
    # print(result)
    all_result.append(result)
    
    
output = {k: [] for k in all_result[0].keys()}

for result in all_result:
    for key in result.keys():
        output[key].append(result[key])

for key in output.keys():
    output[key] = sum(output[key]) / len(output[key])
    
print(output)