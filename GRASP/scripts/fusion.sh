#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:20:00
#SBATCH --export=ALL
#SBATCH -J fusion_unet
#SBATCH --output=train_unet_%x_%j.out
#SBATCH --mem=300000mb
#SBATCH --gres=gpu:2
#SBATCH --partition=gpu_a100_short
#SBATCH --mail-type=ALL


source ~/.bashrc
conda activate grasp

file_numbers="0"
data_dir="/path/to/data"

# Complex example for fusion model (Tensorboard)

# srun python -m GRASP.scripts.train \
#     +EXP=simple2_3c \
#     MODEL=mixtureunet  \
#     DATASET.DATA_DIR="$data_dir" \
#     TRAINER.LIGHTNING_SETTINGS.DEVICES=-1 \
#     TRAINER.FUSED=True \
#     TRAINER.FUSED_AFTER_EPOCHS=50 \
#     TRAINER.LIGHTNING_SETTINGS.STRATEGY="ddp_find_unused_parameters_true" \
#     MODEL.PRE_TRAINED_ANATOMY_CKPT="/path/to/segresnet/model.pt" \
#     MISC.TRAIN.SPLITS="[$file_numbers]" \
#     MODEL.NOF_CHANNELS_NAME="mixtureunet_autopet_prod" \
#     MISC.CHECKPOINT.CKPT_DIR="/path/to/checkpoint" \
#     MISC.LOGGER.LOG_DIR="/path/to/log" \
#     "$@"

# Complex example for fusion model (Wandb)
# put your wandb API key in `GRASP/.env_wandb`
# set -a
# source .env_wandb
# srun python -m GRASP.scripts.train \
#     +EXP=simple2_3c \
#     MODEL=mixtureunet  \
#     MISC.LOGGER.WANDB.PROJECT="AutoPET" \
#     MISC.LOGGER.WANDB.NAME="mymodel" \
#     MISC.LOGGER.WANDB.ENABLED=True \
#     DATASET.DATA_DIR="$data_dir" \
#     TRAINER.LIGHTNING_SETTINGS.DEVICES=-1 \
#     TRAINER.FUSED=True \
#     TRAINER.FUSED_AFTER_EPOCHS=50 \
#     TRAINER.LIGHTNING_SETTINGS.STRATEGY="ddp_find_unused_parameters_true" \
#     MODEL.PRE_TRAINED_ANATOMY_CKPT="/path/to/segresnet/model.pt" \
#     MISC.TRAIN.SPLITS="[$file_numbers]" \
#     MODEL.NOF_CHANNELS_NAME="mixtureunet_autopet_prod" \
#     MISC.CHECKPOINT.CKPT_DIR="/path/to/checkpoint" \
#     MISC.LOGGER.LOG_DIR="/path/to/log" \
#     "$@"

