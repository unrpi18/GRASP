#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=90
#SBATCH --time=00:30:00                    # (HH:MM:SS)
#SBATCH --export=ALL
#SBATCH -J create_json
#SBATCH --output=%x.%j.out
#SBATCH --mem=90000mb
#SBATCH --partition=cpu 
#SBATCH --mail-type=ALL


source ~/.bashrc
conda activate grasp

data_dir="/path/to/data"

# simple example
python -m GRASP.data.autopet.preprocessing \
    DATASET=autopet \
    DATASET.OUTPUT_JSON_DIR="./_assets/split_json" \
    DATASET.DATA_DIR="$data_dir" \
    MISC.USE_CROSS_VALIDATION=True \
    MISC.JSON_KEEP_HEALTHY=True \
    "$@"