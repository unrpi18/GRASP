import sys
import os
sys.path.append(os.path.abspath("./mednext"))
import torch.nn as nn
from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import create_mednext_v1
from GRASP.utils.registry import MODEL

@MODEL.register('MedNeXt')
@MODEL.register_aliases('mednext')
class DKFZ_MedNeXt(nn.Module):
    """
    MedNeXt with registry
    """
    def __init__(self, cfg):
        super().__init__()
        # MODEL misc
        in_channels = cfg.MODEL.IN_CHANNELS    
        out_channels = cfg.MODEL.OUT_CHANNELS
        model_id = cfg.MODEL.MedNeXt.MODEL_ID
        

        # Define model
        self.model = create_mednext_v1(
            num_input_channels=in_channels,
            num_classes=out_channels,
            model_id = model_id
        )
        self._out_channels = out_channels

    @property
    def out_channels(self):
        """Return the output channels of the model."""
        return self._out_channels

    def forward(self, x):
        return self.model(x)
