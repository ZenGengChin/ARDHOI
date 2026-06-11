# [Official] Auto-Regressive Diffusion for Generating 3D Human-Object Interactions


## 1. 📥 Data Preparation

Please first download the original dataset of [OMOMO](https://github.com/lijiaman/omomo_release). Then process the dataset with
```{bash}
mkdir ckpt
mkdir dataset
mv ${OMOMO_PATH} ./dataset/omomo 
```
The *${OMOMO_PATH}* should contain  test_diffusion_manip_seq_joints24.p and train_diffusion_manip_seq_joints24.p

Run the preprocess scripts by 

```{python}
python -m src.dataloader.hoidataset.prepare.omomo
```

## 2. ⚙️ Dependencies

1. Set up the environments by:
    ```{bash}
    conda env create -n ardhoi -f envs.yml
    ```

2. Download the [clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) in `./deps/`

3. Download the pretrained [pointnet](https://drive.google.com/drive/folders/1A0N6-ShWSfMRoiKIv3bNpeu5ZdMM3Xon?usp=sharing) as `./deps/pointnet/`

4. Download the feature extractor model and put them in [ckpt/omomo_motiontextmatch](https://drive.google.com/drive/folders/1DrObDf3tYUsOf4P2L6QJhUsGfUHIAo9p?usp=sharing) and [ckpt/omomo_moementencoder](https://drive.google.com/drive/folders/1cBe_gWdOr92ywqnUaVXIpv1qljQsVZgB?usp=sharing)


## 3. 🔥 Training



## 4. 📊 Evaluation
