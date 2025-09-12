#!/bin/bash

# you must specify the path to the ground truth segmentation and the predicted segmentation
python -m GRASP.scripts.eval \
    MISC.EVAL.SEG_FOLDER="/path/to/seg" \
    MISC.EVAL.PRED_FOLDER="/path/to/pred" \
    "$@"