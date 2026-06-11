# [Official] Auto-Regressive Diffusion for Generating 3D Human-Object Interactions

<h2 align="center"><b>AAAI 2025</b></h2>

![alt text](assets/hoi_teaser.png)

This is the redistribution of the original link.

## 1. Environment Setup

Create and activate the conda environment:

```bash
conda env create -n ardhoi -f envs.yml
conda activate ardhoi
```

If you already created the env before and want to sync it with `envs.yml`:

```bash
conda env update -n ardhoi -f envs.yml --prune
```

## 2. Data and External Checkpoints

### 2.1 OMOMO raw data

Download the original OMOMO dataset from
[OMOMO](https://github.com/lijiaman/omomo_release), then place it under
`./dataset/omomo`.

```bash
mkdir -p ckpt dataset deps
mv ${OMOMO_PATH} ./dataset/omomo
```

`./dataset/omomo` must contain at least:

- `train_diffusion_manip_seq_joints24.p`
- `test_diffusion_manip_seq_joints24.p`
- `captured_objects/`
- `omomo_text_anno/`

### 2.2 Required third-party model files

1. Download [clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14)
and place it at:

```text
deps/clip-vit-large-patch14/
```

2. Download pretrained
[pointnet](https://drive.google.com/drive/folders/1A0N6-ShWSfMRoiKIv3bNpeu5ZdMM3Xon?usp=sharing)
and place it so this file exists:

```text
deps/pointnet/classification/pointnet2_ssg_wo_normals/checkpoints/best_model.pth
```

3. Download feature-extractor checkpoints and place:

- [ckpt/omomo_motiontextmatch](https://drive.google.com/drive/folders/1DrObDf3tYUsOf4P2L6QJhUsGfUHIAo9p?usp=sharing)
  as `ckpt/omomo_motiontextmatch/best.ckpt`
- [ckpt/omomo_moementencoder](https://drive.google.com/drive/folders/1cBe_gWdOr92ywqnUaVXIpv1qljQsVZgB?usp=sharing)
  as `ckpt/omomo_moementencoder/best.ckpt`

Note: `omomo_moementencoder` follows the current config spelling.

4. Download pretrained VAE and ARDHOI place them in ./ckpt/

- [ckpt/](https://drive.google.com/drive/folders/15OAew4ZyLn3OqsLgaEaECKDOMMKXDl6s?usp=sharing)

## 3. OMOMO Preprocessing

Run preprocessing scripts (from repository root):

```bash
python src/dataloader/hoidataset/prepare/omomo/omomo_file.py
python src/dataloader/hoidataset/prepare/omomo/rescale_obj.py
```

After preprocessing, these should exist:

- `dataset/omomo/train/*.npy`
- `dataset/omomo/test/*.npy`
- `dataset/omomo/Mean.npy`
- `dataset/omomo/Std.npy`
- `dataset/omomo/rescaled_objects/*.obj`

## 4. Training

The pipeline is two-stage:

1. train `HOIVAE`
2. train latent AR-diffusion using the trained `HOIVAE`

All main hyperparameters are in `cfg/diffusion/ardiff_omomo.yaml`.

### 4.1 Stage 1: train HOIVAE

```bash
python train/diffusion/train_hoivae_omomo.py
```

This creates:

- `ckpt/<VAE.name>/best.ckpt`
- `ckpt/<VAE.name>/<VAE.name>.yaml`

### 4.2 Stage 2: train AR-diffusion

```bash
python train/diffusion/train_lardiff_omomo.py
```

You can override config values from command line (dotlist style), for example:

```bash
python train/diffusion/train_lardiff_omomo.py \
```

Important: if `ckpt/<ardiff.name>/<ardiff.name>.yaml` already exists, the script
reloads that saved config. Use a new `ardiff.name` (or remove that folder) if
you want new hyperparameters to take effect.

## 5. Evaluation

Run:

```bash
python test/eval/eval_ardhoi.py
```

Prerequisites:

- `ckpt/<ardiff.name>/last.ckpt` exists
- all dependencies in Sections 2 and 3 are ready

The script evaluates 20 repetitions and prints averaged metrics as a Python
dictionary (including keys such as `FID`, `Diversity`, `Matching_score`,
`R_precision_top_k`).

