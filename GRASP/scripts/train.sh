#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:20:00
#SBATCH --export=ALL
#SBATCH -J unet
#SBATCH --output=train_unet_%x_%j.out
#SBATCH --mem=300000mb
#SBATCH --gres=gpu:2
#SBATCH --partition=gpu_a100_short
#SBATCH --mail-type=ALL

source ~/.bashrc
conda activate grasp


file_numbers="1 2"
data_dir="/path/to/data"

# simple example
# srun python -m GRASP.scripts.train \
#     +EXP=simple1_2c \
#     DATASET.DATA_DIR="$data_dir" \
#     MODEL=unet  \
#     "$@"

# you can also train the model with segresnet and specify the checkpoint and log directory
# srun python -m GRASP.scripts.train \
#     +EXP=simple2_3c \
#     DATASET.DATA_DIR="$data_dir" \
#     MODEL=segresnet  \
#     MISC.TRAIN.SPLITS="[$file_numbers]" \
#     MISC.CHECKPOINT.CKPT_DIR="/path/to/checkpoint" \ 
#     MISC.LOGGER.LOG_DIR="/path/to/log" \
#     "$@"

# you can also train the model with mednext and specify the checkpoint and log directory and for the hecktor dataset
# srun python -m GRASP.scripts.train \
#     DATASET=hecktor \
#     +EXP=simple1_2c_hecktor \
#     DATASET.DATA_DIR="$data_dir" \
#     MODEL=mednext  \
#     TRAINER.LIGHTNING_SETTINGS.STRATEGY="ddp_find_unused_parameters_true" \
#     MISC.TRAIN.SPLITS="[$file_numbers]" \
#     MISC.CHECKPOINT.CKPT_DIR="/path/to/checkpoint" \ 
#     MISC.LOGGER.LOG_DIR="/path/to/log" \
#     "$@"


# For the default setting, please refer to the config files in `GRASP/_config/default.yaml`.