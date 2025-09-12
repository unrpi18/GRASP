import torch
import nibabel as nib
import numpy as np
import json
import os
import glob
from pathlib import Path
import hydra
from loguru import logger
from tqdm import tqdm
from GRASP.metrics.customer.fp_fn_voxels import AutoPETMetricAggregator
from CCMetrics import CCDiceMetric

def calculate_metrics(cfg):
    f"""
    This script computes evaluation metrics on predictions and ground truth that are not calculated during training.  
    During training, only the Dice score is used as the primary metric to select the best model, and healthy patients are excluded from the calculation.  
    Here, we additionally compute CC-Dice, FPV, and FNV.  Note that the healthy patient is included in the calculation of FPV and FNV.
    The CC-Dice is calculated using the CCMetrics library. For more details, see: https://github.com/alexanderjaus/CC-Metrics.  

    Of course, you can also compute additional metrics during training (see metrics/loss_fn_template.py).  
    Don't forget to add the corresponding metric name in the config file (_config/_conf_trainer.yaml).
    """
    gt_folder = cfg.MISC.EVAL.SEG_FOLDER
    pred_folder = cfg.MISC.EVAL.PRED_FOLDER
    results_path = Path(gt_folder).parent
    
    cc_dice = CCDiceMetric(cc_reduction="patient", use_caching=False)
    fp_fn_aggregator = AutoPETMetricAggregator()
    
    gt_files = sorted(glob.glob(os.path.join(gt_folder, "*.nii.gz")))
    processed = 0
    
    for gt_path in tqdm(gt_files, desc="Calculating metrics"):
        # file matching
        file_name = Path(gt_path).stem.split('.')[0]
        pred_file = '_'.join(file_name.split('_')[1:]) + ".nii.gz"
        pred_path = os.path.join(pred_folder, f"PRED_{pred_file}")
        
        if not os.path.exists(pred_path):
            continue
            
        # load data
        gt = nib.load(gt_path).get_fdata()
        pred = nib.load(pred_path).get_fdata()
        
       
            
        # calculate FP/FN
        fp_fn_aggregator.update(pred, gt)
        
        # calculate CC-Dice
        # skip healthy patient
        if np.all(gt == 0):
            continue
        
        pred_tensor = torch.from_numpy(pred).float()
        gt_tensor = torch.from_numpy(gt).float()
        
        # Background (channel 0) and Foreground (channel 1)
        pred_bg = (pred_tensor == 0).float()
        pred_fg = (pred_tensor > 0).float()
        pred_onehot = torch.stack([pred_bg, pred_fg], dim=0).unsqueeze(0)  # [1, 2, D, H, W]
        
        gt_bg = (gt_tensor == 0).float() 
        gt_fg = (gt_tensor > 0).float()
        gt_onehot = torch.stack([gt_bg, gt_fg], dim=0).unsqueeze(0)
        cc_dice(y_pred=pred_onehot, y=gt_onehot)
        
        processed += 1
    
    # get results
    cc_dice_results = cc_dice.cc_aggregate(mode="patient")
    fp_fn_metrics = fp_fn_aggregator.compute()
    volume = np.prod(cfg.DATASET.SPACING_MEDIAN) / 1000 #e,g, [2.04, 2.04, 3.0] for AutoPET also see config file in DATASET/autopet.yaml
    
    results = {
        "processed_samples": processed,
        "cc_dice": {
            "mean": cc_dice_results.mean().item(),
            "std": cc_dice_results.std().item(),
        },
        "fp_volume_ml": fp_fn_metrics["false_positives"] * volume,
        "fn_volume_ml": fp_fn_metrics["false_negatives"] * volume,
    }
    
    # save and print
    with open(os.path.join(results_path, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"CC-Dice: {results['cc_dice']['mean']:.4f} ± {results['cc_dice']['std']:.4f}")
    logger.info(f"FP: {results['fp_volume_ml']:.2f} ml, FN: {results['fn_volume_ml']:.2f} ml")

@hydra.main(config_path="../_config", config_name="default.yaml", version_base=None)
def main(cfg):
    calculate_metrics(cfg)

if __name__ == "__main__":
    main()