from GRASP.metrics import loss_fn_template
from loguru import logger
from GRASP.utils.registry import VALIDATION_APPROACH
from typing import List
class MetricsFactory:
    """
        Ultimately creates metrics objects
        It's fixed, should not be changed!
        Only change loss fn template
        Examples::
            MetricsFactory = MetricsFactory()
            loss, metrics = MetricsFactory(loss_name='DiceCE', metric_names=['Dice','HD','NSD'])
    """

    def __init__(self):
        pass
    def __call__(self, loss_name:str, metric_names: List[str], validation_approach_name: str):
        loss = self._create_training_loss(loss_name)
        metrics = {name: self._create_validation_metric(name) for name in metric_names if self._create_validation_metric(name) is not None}
        validation_approach = self._get_validation_approach(validation_approach_name)
        return loss, metrics, validation_approach

    @staticmethod
    def _create_training_loss(loss_name):
        return loss_fn_template.TRAINING_LOSS_FN.get(loss_name)
        

    @staticmethod
    def _create_validation_metric(metric_name):
        return loss_fn_template.VALIDATION_METRIC.get(metric_name)
    
    @staticmethod
    def _get_validation_approach(approach_name):
        return VALIDATION_APPROACH[approach_name]
        