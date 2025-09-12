import lightning as L
import os
from torch.utils.data import Dataset
from typing import Optional
from omegaconf import DictConfig
from typing import Optional
from monai.data import Dataset, DataLoader, pad_list_data_collate
import json
from GRASP.data.transform.transform import build_transforms


class PatchDataModule(L.LightningDataModule):
    def __init__(self, 
                 cfg: DictConfig,
                 split: int
                 ):
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.dataset_json_path = f"{cfg.DATASET.JSON_PATH_DIR}/dataset_split_{split}.json"
        
        
    def prepare_data(self):
        pass
    
    def setup(self, stage: Optional[str] = None):
        # Called on every GPU
        with open(self.dataset_json_path, "r") as f:
            self.dataset = json.load(f)
        
        train_files = self.dataset["TRAINING"]
        val_files = self.dataset["VALIDATION"]
        self._add_full_paths(train_files)
        self._add_full_paths(val_files)
        
        train_transforms = build_transforms(self.cfg, is_train=True)
        val_transforms = build_transforms(self.cfg, is_train=False)
        
        self.train_dataset = Dataset(train_files, transform=train_transforms)
        self.val_dataset = Dataset(val_files, transform=val_transforms)
    
    def _add_full_paths(self, files_list):
        # add the full paths to the files_list
        dataset_base_path = self.cfg.DATASET.DATA_DIR
        for file_dict in files_list:
            for key, relative_path in file_dict.items():
                if key in self.cfg.TRANSFORM.KEYS:
                    file_dict[key] = os.path.join(dataset_base_path, relative_path)
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.cfg.DATALOADER.BATCH_SIZE,
            num_workers=self.cfg.DATALOADER.NUM_WORKERS,
            collate_fn=pad_list_data_collate,
            persistent_workers=True,
            shuffle=True,
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=1,
            num_workers=self.cfg.DATALOADER.NUM_WORKERS,
            collate_fn=pad_list_data_collate,
            persistent_workers=True,
            shuffle=False,
        )

    



if __name__ == "__main__":
  pass