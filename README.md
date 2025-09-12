
<h1 align="center">GRASPing Anatomy to Improve Pathology Segmentation</h1> 
<h3 align="center">MICCAI 2025 MLMI Workshop</h3>

<p align="center">
    <a href="https://arxiv.org/abs/2508.03374">
    <img src="https://img.shields.io/badge/PDF-arXiv-brightgreen" /></a>
    <a href="https://github.com/alexanderjaus/APEx/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" /></a>
</p>


## Description

GRASP (Guided Representation Alignment for the Segmentation of Pathologies) is a plug-and-play framework that leverages existing anatomy models to improve pathology segmentation. By combining anatomical pseudo-labels with transformer-based feature alignment, GRASP enhances segmentation accuracy without requiring auxiliary losses or retraining.

Below is an example visualization of the GRASP process:

![GRASP Workflow](resources/GRASP.png)

For more details, you can read the full paper [here](https://arxiv.org/abs/2508.03374).

## Install Dependencies
```bash
git clone --recursive https://github.com/unrpi18/GRASP.git
cd GRASP
conda create -n grasp python=3.10
conda activate grasp
pip install poetry
poetry install
```

## Configuration

We use [Hydra](https://hydra.cc/) for configuration, allowing you to append configs directly to the main command when running a script.

The configuration files are located in `GRASP/_config`.

The structure of the configuration files is as follows:

```
GRASP/
├── _config/
|   ├── DATASET/
|   |   ├── autopet.yaml
|   |   ├── hecktor.yaml
|   ├── EXP/
|   |   ├── base_2d.yaml
|   |   ├── simple1_2d.yaml
|   |   ├── simple1_2d_hecktor.yaml
|   |   ├── simple2_3d.yaml
|   |   ├── simple2_3d_hecktor.yaml
|   |   ├── ...
|   ├── LOADER/
|   ├── MODEL/
|   |   ├── unet.yaml
|   |   ├── mednext.yaml
|   |   ├── ...
|   ├── _conf_common.yaml
|   ├── _conf_transform.yaml
│   ├── _conf_common.yaml
│   ├── _conf_transform.yaml
│   ├── ...
```

Most configuration files are self-explanatory. You can modify them to suit your needs. We recommend using the provided configuration files as a starting point.

## Hardware Requirements

We conducted experiments on 4 H100 GPUs (94GB). 4 A100 GPUs (80GB) should also be sufficient.
A100 with 40GB cannot handle models such as MedNeXt, but other models can be trained successfully.

If you encounter the error `RuntimeError: CUDA out of memory`, you can try reducing the batch size or clearing the feature buffers at the end of training epochs by running `python GRASP/engine/trainer.py on_train_batch_end` to avoid this error.

## Dataset Preparation

We evaluate the model on the [AutoPET](https://www.cancerimagingarchive.net/) and [HECKTOR](https://hecktor.grand-challenge.org) datasets. Please download the respective datasets.

After preparing the original datasets, you can either use the provided JSON files in `_assets/split_json` or create them manually by modifying `GRASP/data/autopet/preprocessing.py` or `GRASP/data/hecktor/generate_hecktor_json.py`.

> **Note**: For HECKTOR, you need to perform resampling first. Please refer to `GRASP/data/hecktor/resample_pt.py` for more details.


## Anatomy Knowledge

We use two sources of pretrained models for the anatomy models in bottleneck fusion:
- [SegResNet](https://huggingface.co/MONAI/wholeBody_ct_segmentation/tree/0.2.7)
- [Atlas-based models](https://github.com/alexanderjaus/AtlasDataset)

For input-level integration, we mainly use [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) for third-channel integration.
After dataset preparation, you need to follow the TotalSegmentator instructions to obtain anatomy labels.

## Training & Inference

In `GRASP/scripts/train.sh`, we provide a minimal training script for the training process.
You can modify the script to suit your needs.

#### Simple Example
```sh
python -m GRASP.scripts.train \
    +EXP=simple1_2c \  # the experiment name
    DATASET.DATA_DIR="$data_dir" \  # the root directory of the dataset, which are used to add the data path during the training
    MODEL=unet  \  # the model name
    "$@"
```

#### Complex Example for Fusion Model (Tensorboard)
```sh
python -m GRASP.scripts.train \
    +EXP=simple1_2d \  # the experiment name
    MODEL=mixtureunet  \  # the model name
    DATASET.DATA_DIR="$data_dir" \  # the root directory of the dataset, which are used to add the data path during the training
    TRAINER.LIGHTNING_SETTINGS.DEVICES=-1 \  # the number of GPUs to use
    TRAINER.FUSED=True \ # whether to use feature fusion
    TRAINER.FUSED_AFTER_EPOCHS=50 \ # the epoch to start feature fusion
    TRAINER.LIGHTNING_SETTINGS.STRATEGY="ddp_find_unused_parameters_true" \
    MODEL.PRE_TRAINED_ANATOMY_CKPT="/path/to/segresnet/model.pt" \  # the path to the pretrained anatomy model
    MISC.TRAIN.SPLITS="[$file_numbers]" \  # the data splits to use
    MODEL.NOF_CHANNELS_NAME="mixtureunet_autopet_prod" \
    MISC.CHECKPOINT.CKPT_DIR="/path/to/checkpoint" \  # the path to the checkpoint
    MISC.LOGGER.LOG_DIR="/path/to/log" \  # the path to the log e.g., for tensorboard
    "$@"
```

#### Complex Example for Fusion Model (Wandb)

1. Put your wandb API key in `GRASP/.env_wandb`
2. Run the following command:

```sh
source ~/.bashrc
conda activate grasp
set -a
source .env_wandb
python -m GRASP.scripts.train \
    +EXP=simple1_2c \
    ... # other arguments
    MISC.LOGGER.WANDB.PROJECT="AutoPET" \
    MISC.LOGGER.WANDB.NAME="mymodel" \
    MISC.LOGGER.WANDB.ENABLED=True \
    MISC.CHECKPOINT.CKPT_DIR="/path/to/checkpoint" \
    MISC.LOGGER.LOG_DIR="/path/to/log" \
    TRAINER.LIGHTNING_SETTINGS.MAX_EPOCHS=301 \  # the number of epochs to train
    TRAINER.LIGHTNING_SETTINGS.CHECK_VAL_EVERY_N_EPOCH=100 \  # the number of epochs to check the validation
    "$@"
```

You can change the experiment name, dataset directory, and model name to suit your needs. Note that the experiment name and model name should be consistent with the configuration files in `GRASP/_config`.

*Available Experiments and Models*:
- DATASET: autopet, hecktor
- EXP: simple1_2c, simple2_3c, simple1_2c_hecktor, simple2_3c_hecktor
- MODEL: unet, mirrorunet, mixtureunet, segresnet, mirrorsegresnet, mednext, mirrormednext, mixturemednext

### Inference & Evaluation

For inference, use the same approach as the training script, but execute `GRASP/scripts/infer.py`.

```sh
python -m GRASP.scripts.infer \
    +EXP=simple1_2c \
    DATASET.DATA_DIR="$data_dir" \
    MODEL=unet  \
    MISC.TRAIN.SPLITS="[$file_numbers]" \
    "$@"
    # same as your training script!
```

For evaluation, you can use the `GRASP/scripts/eval.sh` script.
```sh
python -m GRASP.scripts.eval \
    MISC.EVAL.SEG_FOLDER="$seg_folder" \ # the path to the ground truth segmentation
    MISC.EVAL.PRED_FOLDER="$pred_folder" \ # the path to the predicted segmentation (from the inference script)
    "$@"
```

### Warmstart

You can also warmstart the training from a checkpoint:
```sh
python -m GRASP.scripts.train \
    +TRAINER.WARMSTART_CKPT="'$ckpt_path'" \ # here you can specify the checkpoint path you want to warmstart from
    TRAINER.WARMSTART=True \ # you need to set this to True
    ... # other arguments, same as your previous training script
    "$@"
```

## MISC

Here we summarize some miscellaneous configurations that, in principle, do not belong to the main pipeline.

### Multi-label Training

After obtaining the anatomy labels, you can train the model with multi-label training by setting different model names in the configuration files and adjusting the output channels in the model configuration.

The following table shows the multi-label training configuration we used for the AutoPET dataset as described in the paper:

![Multi-label Training](resources/multilabel.png)

### Multi-task training

In multi-task training, we train the model with both pathology and anatomy labels.
You should modify the original code in the model to support multi-task training, e.g., implementing two outputs in the model.

![Multi-task Training](resources/multitask.png)

### Fine-tuning the anatomy model

The anatomy model is typically trained using CT-only data. In our case, we fine-tune the anatomy model using PET/CT on the pathology dataset by randomly initializing the PET channels while keeping the pretrained CT channel weights. Our pretrained anatomy model (e.g., UNet) is trained for up to 400 epochs only. For the MONAI-based SegResNet anatomy model, it was trained for up to 4000 epochs, which may not be compatible with our GRASP epoch settings (max 300 epochs).


## Citation

If you use our code, please cite our work:
```
@article{li2025grasping,
  title={GRASPing Anatomy to Improve Pathology Segmentation},
  author={Li, Keyi and Jaus, Alexander and Kleesiek, Jens and Stiefelhagen, Rainer},
  journal={arXiv preprint arXiv:2508.03374},
  year={2025}
}
```

You may also cite the following related work:
### Atlas-based models
```
@article{jaus2023towards,
  title={Towards Unifying Anatomy Segmentation: Automated Generation of a Full-body CT Dataset via Knowledge Aggregation and Anatomical Guidelines},
  author={Jaus, Alexander and Seibold, Constantin and Hermann, Kelsey and Walter, Alexandra and Giske, Kristina and Haubold, Johannes and Kleesiek, Jens and Stiefelhagen, Rainer},
  journal={arXiv preprint arXiv:2307.13375},
  year={2023}
}

```
### TotalSegmentator
```
@article{wasserthal2023totalsegmentator,
  title={TotalSegmentator: robust segmentation of 104 anatomic structures in CT images},
  author={Wasserthal, Jakob and Breit, Hanns-Christian and Meyer, Manfred T and Pradella, Maurice and Hinck, Daniel and Sauter, Alexander W and Heye, Tobias and Boll, Daniel T and Cyriac, Joshy and Yang, Shan and others},
  journal={Radiology: Artificial Intelligence},
  volume={5},
  number={5},
  pages={e230024},
  year={2023},
  publisher={Radiological Society of North America}
}
```
