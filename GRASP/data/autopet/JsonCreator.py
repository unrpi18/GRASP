import json
import os
from typing import List, Dict
from monai.data import partition_dataset
from omegaconf import DictConfig
from GRASP._config._conf_preprocessing import PreprocessingConfig

class JsonSetCreator:
    """
    A class for creating JSON dataset splits.

    This class takes a list of image channel dictionaries and a dataset name,
    then creates JSON files containing train, validation, and optionally test splits.

    Attributes:
        dataset_name (str): The name of the dataset.
        all_channels_images (List[Dict[str, str]]): A list of dictionaries, each containing paths to different image channels.
    """

    def __init__(self, all_channels_images: List[Dict[str, str]]):
        """
        Initialize the JsonSetCreator.

        Args:
            all_channels_images (List[Dict[str, str]]): A list of dictionaries, each containing paths to different image channels.
            dataset_name (str): The name of the dataset.
        """
        self.all_channels_images = all_channels_images
        
    def __call__(self, cfg: DictConfig):
        """
        Call method to initiate the data splitting process.

        Args:
            cfg (DictConfig): Configuration object containing preprocessing parameters.
        """
        preprocessing_config = PreprocessingConfig()
        dataset_config = cfg.DATASET
        preprocessing_config.DATASET_NAME = dataset_config.NAME
        self.OUTPUT_JSON_DIR = os.path.join(dataset_config.OUTPUT_JSON_DIR, dataset_config.NAME)
        self.json_limited_num = cfg.MISC.JSON_LIMITED_NUM
        if self.json_limited_num > 0:
            self.all_channels_images = self.all_channels_images[:self.json_limited_num]

        if cfg.MISC.USE_CROSS_VALIDATION:
            self._split_data_cross_validation(preprocessing_config)
        else:
            self._split_data_random(preprocessing_config)

    def _split_data_random(self, preprocessing_config: PreprocessingConfig):
        """
        Split the data using random partitioning (original method).

        This method uses the MONAI partition_dataset function to split the data
        according to the ratios specified in the configuration.

        Args:
            preprocessing_config (PreprocessingConfig): Configuration object containing preprocessing parameters.
        """
        ratios = preprocessing_config.SPLIT_RATIOS
        n_splits = preprocessing_config.SPLIT_NUMBER
        assert len(ratios) <= 3, "The 'ratios' list should have at most 3 elements (train, validation, test)."
        assert sum(ratios) == 1, "The 'ratios' list should sum to 1."

        for i in range(n_splits):
            partitioned_files = partition_dataset(
                data=self.all_channels_images,
                ratios=ratios,
                shuffle=True, seed=i 
            )
            train_files, val_files = partitioned_files[:2]
            test_files = partitioned_files[2] if len(partitioned_files) == 3 else None
            
            self._create_and_save_split(
                preprocessing_config, i, train_files, val_files, 
                test_files if test_files is not None else []
            )

    def _split_data_cross_validation(self, preprocessing_config: PreprocessingConfig):
        """
        Split the data using K-fold cross validation.

        Args:
            preprocessing_config (PreprocessingConfig): Configuration object containing preprocessing parameters.
        """
        from sklearn.model_selection import KFold
        import numpy as np
        
        n_splits = preprocessing_config.SPLIT_NUMBER
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        data_indices = np.arange(len(self.all_channels_images))
        
        for fold_idx, (train_indices, val_indices) in enumerate(kfold.split(data_indices)):
            train_files = [self.all_channels_images[i] for i in train_indices]
            val_files = [self.all_channels_images[i] for i in val_indices]
            
            self._create_and_save_split(
                preprocessing_config, fold_idx, train_files, val_files, []
            )

    def _create_and_save_split(self, preprocessing_config: PreprocessingConfig, 
                              split_index: int, train_files: List, val_files: List, 
                              test_files: List):
        """
        Create template variables and save the split.

        Args:
            preprocessing_config: Configuration object
            split_index: Index of the current split/fold
            train_files: Training data files
            val_files: Validation data files
            test_files: Test data files
        """
        dataset_template = preprocessing_config.JSON_TEMPLATE
        
        template_vars = {}
        all_information = [
            preprocessing_config.DATASET_NAME,
            split_index,
            len(train_files),
            len(val_files),
            len(test_files),
            train_files,
            val_files,
            test_files
        ]
        
        for key, value in zip(dataset_template.FIELD_ORDER, all_information):
            template_vars[key] = value
            
        self._save(json_template=template_vars, split_index=split_index)

    def _save(self, json_template, split_index: int) -> None:
        """
        Save the dataset split information to a JSON file.
        The json file will be saved in the OUTPUT_JSON_DIR with the name format "dataset_split_{split_index}.json".

        Args:
            json_template: The dataset split information to be saved.
            split_index (int): The index of the current split.
        """
        output_dir = self.OUTPUT_JSON_DIR
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, f"dataset_split_{split_index}.json"), "w") as json_file:
            json.dump(json_template, json_file, indent=4)
        print(f"Written into {output_dir}")
