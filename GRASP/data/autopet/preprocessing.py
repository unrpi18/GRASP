import glob
import json
import os
import re
from pathlib import Path
from typing import List
from omegaconf import DictConfig
from .JsonCreator import JsonSetCreator
from loguru import logger
import nibabel as nib
import numpy as np
__all__ = ["collect_all_channels_data"]


def collect_all_channels_data(cfg: DictConfig) -> None:
    """
    Use this method to generate the appropriate json file for the dataset.
    :param cfg: Hydra configuration object
    """
    data_dir = cfg.DATASET.DATA_DIR
    precise_pattens = cfg.DATASET.PRECISE_PATTERNS
    blur_patten = cfg.DATASET.BLUR_PATTEN
   

    all_channels_images = []
    collected_all_channels_images = {key: [] for key in precise_pattens.keys()}
    for patten_name, patten_regex in precise_pattens.items():
        searching_images = _collect_data(data_dir, blur_patten, patten_regex)
        collected_all_channels_images[patten_name] = searching_images  # already sorted

    num_samples = len(next(iter(collected_all_channels_images.values())))
    # 1:1 mapping
    for i in range(num_samples):
        sample = {key: collected_all_channels_images[key][i] for key in collected_all_channels_images}
        if not cfg.MISC.JSON_KEEP_HEALTHY:
            seg_path = os.path.join(data_dir, sample['SEG'])
            seg_img = nib.load(seg_path)
            seg_data = seg_img.get_fdata()
            if np.any(seg_data == 1):
                all_channels_images.append(sample)
        else:
            all_channels_images.append(sample)
        
    logger.info(f"all_channels_images: {all_channels_images}")

    JsonSetCreator(all_channels_images)(cfg)


def _collect_data(data_dir: str, blur_patten: str, precise_patten: str = None) -> List[str]:
    f"""
    :param data_dir: given the root path of the dataset
    :param blur_patten: see example
    :param precise_patten:  see example
    :return: sorted Path list of corresponding files will not consider the root dir also see {_remove_extension_path}.
    
    Examples:
            nnUnet_Structure = collect_data(${data_dir}, blur_patten='*.nii.gz',
                                    precise_patten=r'PETCT_(\w+)_(\d{2})_(\d{4})\.nii\.gz')
            Normal = collect_data(${data_dir}, blur_patten='CTres.nii.gz')
    """
    searching_images = sorted(glob.glob(os.path.join(data_dir, '**', blur_patten), recursive=True))

    if precise_patten is not None:
        regex = re.compile(precise_patten)
        searching_images = [f for f in searching_images if regex.search(f)]

    searching_images = _remove_extension_path(data_dir, searching_images)
    return searching_images


def _remove_extension_path(data_dir, images: List[str]):
    f"""
    private method. It's already integrated into the `{_collect_data}`
    :param data_dir: used for counting the number of useless file paths as we need to copy dataset into slurm tmp dir.
    :param images: all images after glob operations
    :return: a clean path image list
    """
    extension_prefix = len(Path(data_dir).parts)
    images = [str(Path(*Path(f).parts[extension_prefix:])) for f in images]
    return images


if __name__ == '__main__':
    import hydra
    from omegaconf import OmegaConf

    @hydra.main(config_path="../../_config", config_name="default.yaml", version_base=None)
    def main(cfg: DictConfig):
        f"""
        Entry point for generating the JSON files for dataset splits.
        The JSON files will be saved in the directory specified by `cfg.DATASET.OUTPUT_JSON_DIR`.
        Each JSON file will be named in the format "dataset_split_{{split_index}}.json".
        Also refer to the `JsonSetCreator._save` method for more details in `JsonSetCreator.py`.
        """
        collect_all_channels_data(cfg)
    main()
