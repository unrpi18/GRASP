from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from CCMetrics import CCDiceMetric
import torch




TRAINING_LOSS_FN = {
    "DiceCE": DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True),
}

VALIDATION_METRIC = {
    "Dice": DiceMetric(include_background=False, reduction="mean", get_not_nans=False),
    "CC-Dice": CCDiceMetric(cc_reduction="patient", use_caching=False),
}

