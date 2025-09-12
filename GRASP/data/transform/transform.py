import GRASP.utils.registry as registry
import torch
import numpy as np
from monai.transforms import (
    EnsureChannelFirstd,
    LoadImaged,
    RandFlipd,
    RandRotate90d,
    SignalFillEmptyd,
    Compose,
    ConcatItemsd,
    ToTensord,
    RandShiftIntensityd,
    CropForegroundd,
    Orientationd,
    Spacingd,
    Transform,
    MapTransform,
    NormalizeIntensityd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandCropByPosNegLabeld,
    LambdaD,
)
from GRASP.utils.registry import TRANSFORMS
from loguru import logger
from itertools import chain
from functools import partial
__ALL__ = ['build_transforms']

def build_transforms(cfg,is_train=True) -> Compose:
    """
    build the transforms for the training and validation
    args:
        cfg: DictConfig, the config file: _config/_conf_transform.py
        is_train: bool, if the transforms are for training or validation
    returns:
        transform: Compose, the transforms for the training or validation
    """
    if is_train:
        transforms_list = cfg.TRANSFORM.TRAINING_LIST
    else:
        transforms_list = cfg.TRANSFORM.VALIDATION_LIST
        
    logger.info(f"the transforms list is {transforms_list} :- {'training' if is_train else 'validation'}")
        
    transform = Compose(list(chain.from_iterable(TRANSFORMS[name](cfg) for name in transforms_list)))
 
    return transform


@registry.TRANSFORMS.register('load')
def load_images(cfg) -> list[Transform]:
    return [
        LoadImaged(cfg.TRANSFORM.KEYS),
        EnsureChannelFirstd(cfg.TRANSFORM.KEYS),
        Orientationd(cfg.TRANSFORM.KEYS, axcodes="RAS"),
        Spacingd(
            keys=cfg.TRANSFORM.KEYS,
            pixdim=cfg.TRANSFORM.LOADING.SPACINGD.PIXDIM,
            mode=cfg.TRANSFORM.LOADING.SPACINGD.MODE
        ),
    ]

def normalize_multilabel(x, num_labels):
    x = x.to(torch.float32)
    x = x / num_labels
    x = torch.round(x * (num_labels)) / (num_labels)
    return x

@registry.TRANSFORMS.register('normalization')
def normalization(cfg) -> list[Transform]:
    transforms = [
        #Clip according to percentile in CT (nnUnet Rule)
        ClipPercentaged(
            keys=[cfg.TRANSFORM.CT_KEYS],
            lower_percentile=cfg.TRANSFORM.NORMALIZATION.ClipPercentaged.LOWER_PERCENTILE_CTRES,
            upper_percentile=cfg.TRANSFORM.NORMALIZATION.ClipPercentaged.UPPER_PERCENTILE_CTRES
        ),
        #Clip according to percentile in PET 
        #(include more varienty: Hypothesis: We should not clip off the spikes too much)
        ClipPercentaged(
            keys=[cfg.TRANSFORM.PET_KEYS],
            lower_percentile=cfg.TRANSFORM.NORMALIZATION.ClipPercentaged.LOWER_PERCENTILE_SUV,
            upper_percentile=cfg.TRANSFORM.NORMALIZATION.ClipPercentaged.UPPER_PERCENTILE_SUV
        ),
        #Noramlize the CT image. This has been done according to the nnUnet dataset fingerprint style
        NormalizeIntensityd(
            keys=[cfg.TRANSFORM.CT_KEYS],
            subtrahend=cfg.TRANSFORM.NORMALIZATION.NormalizeIntensityd.SUBTRAHEND_CTRES,
            divisor=cfg.TRANSFORM.NORMALIZATION.NormalizeIntensityd.DIVISOR_CTRES
        ),
        #Normalize PET image. This has been calculated according to the nnUnet dataset fingerprint style
        NormalizeIntensityd(
            keys=[cfg.TRANSFORM.PET_KEYS],
            subtrahend=cfg.TRANSFORM.NORMALIZATION.NormalizeIntensityd.SUBTRAHEND_SUV,
            divisor=cfg.TRANSFORM.NORMALIZATION.NormalizeIntensityd.DIVISOR_SUV
        ),
        
    ]
    if not cfg.DATALOADER.REMOVE_ANA:
        # normalize the ANA image 117 totalsegmentator labels + 1 background = 118 labels
        transforms.append(LambdaD(keys=[cfg.TRANSFORM.ANA_KEYS], 
                func=partial(normalize_multilabel, num_labels=118)))
    return transforms

def select_fn(cfg,x):
    return x > cfg.TRANSFORM.PATCHIFY.CT_THRESHOLD

@registry.TRANSFORMS.register('patchification')
def patchify(cfg) -> list[Transform]:
    return [
       CropForegroundd(
            keys=cfg.TRANSFORM.KEYS,
            source_key=cfg.TRANSFORM.CT_KEYS,
            select_fn=partial(select_fn, cfg)
        ),
        RandCropByPosNegLabeld(
            keys=cfg.TRANSFORM.KEYS,
            label_key=cfg.TRANSFORM.LABEL_KEYS,
            spatial_size=cfg.TRANSFORM.PATCHIFY.RandCropByPosNegLabeld.PATCH_SIZE,
            pos=2,
            neg=1,
            num_samples=4,
            image_key=cfg.TRANSFORM.CT_KEYS,
            image_threshold=cfg.TRANSFORM.PATCHIFY.CT_THRESHOLD,
       )
    ]
@registry.TRANSFORMS.register('DA')
def data_augmentation(cfg) -> list[Transform]:
    return [
         # random flip along the spatial axis (all axes)
        RandFlipd(keys=cfg.TRANSFORM.KEYS, 
                  spatial_axis=[0], 
                  prob=cfg.TRANSFORM.DA.RAND_FLIP.PROBABILITY # default set to 0.05
                  ),
        RandFlipd(keys=cfg.TRANSFORM.KEYS, 
                  spatial_axis=[1], 
                  prob=cfg.TRANSFORM.DA.RAND_FLIP.PROBABILITY # default set to 0.05
                  ),
        RandFlipd(keys=cfg.TRANSFORM.KEYS, 
                  spatial_axis=[2], 
                  prob=cfg.TRANSFORM.DA.RAND_FLIP.PROBABILITY # default set to 0.05
                  ),
        RandRotate90d(keys=cfg.TRANSFORM.KEYS, 
                      prob=cfg.TRANSFORM.DA.RAND_ROTATE.PROBABILITY # default set to 0.05
                      ),
        
        
        RandGaussianNoised(keys=cfg.TRANSFORM.DA.IMAGE.KEYS, std=0.1, prob=0.15),
        RandGaussianSmoothd(
            keys=cfg.TRANSFORM.DA.IMAGE.KEYS,
            sigma_x=(0.5, 1),
            sigma_y=(0.5, 1),
            sigma_z=(0.5, 1),
            prob=0.2,
        ),
        RandShiftIntensityd(
            keys=cfg.TRANSFORM.DA.IMAGE.KEYS,
            offsets=cfg.TRANSFORM.DA.RAND_SHIFT.OFFSETS,
            prob=cfg.TRANSFORM.DA.RAND_SHIFT.PROBABILITY # default set to 0.1
        ),
       
        
    ]

@registry.TRANSFORMS.register('misc')
def misc(cfg) -> list[Transform]:
    return [
        SignalFillEmptyd(
            keys=cfg.TRANSFORM.KEYS
            ),
        ConcatItemsd(
            keys=cfg.TRANSFORM.MISC.CONCAT_KEYS, 
            name=cfg.TRANSFORM.CONCAT_NAME, 
            dim=0),
        ToTensord(keys=cfg.TRANSFORM.MISC.TO_TENSOR)
    ]


class ClipPercentiles(Transform):
    def __init__(self, lower_percentile:float, upper_percentile:float) -> None:
        super().__init__()
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile

    def __call__(self, img:torch.Tensor):
        lower_threshold =   np.quantile(img,self.lower_percentile)
        upper_threshold = np.quantile(img,self.upper_percentile)
        return torch.clamp(img, min=lower_threshold, max=upper_threshold)

#Dictionary based wrapping
class ClipPercentaged(MapTransform):
    def __init__(self, keys, lower_percentile: float, upper_percentile: float) -> None:
        super().__init__(keys)
        self.clip_transform = ClipPercentiles(lower_percentile, upper_percentile)
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            d[key] = self.clip_transform(d[key])
        return d
    
