import json
import hydra
from omegaconf import DictConfig
from pathlib import Path
import nibabel as nib
import numpy as np

def update_json_structure(cfg: DictConfig):
    data_dir = cfg.DATASET.DATA_DIR
    json_path_dir = cfg.DATASET.JSON_PATH_DIR
    for path in Path(json_path_dir).glob("*.json"):
        with open(path, "r") as f:
            data = json.load(f)
        
        for type in ["TRAINING", "VALIDATION"]:
            for entry in data[type]:
                seg = entry["SEG"]
                seg_path = Path(data_dir) / seg
                seg_data = nib.load(seg_path).get_fdata()
                if np.any(seg_data == 1):
                    entry["DIAGNOSIS"] = "POSITIVE"
                else:
                    entry["DIAGNOSIS"] = "NEGATIVE"
        with open(path, "w") as f:
            json.dump(data, f, indent=4)



@hydra.main(config_path="../_config", config_name="default.yaml", version_base=None)
def main(cfg: DictConfig):
    update_json_structure(cfg)


if __name__ == "__main__":
    main()