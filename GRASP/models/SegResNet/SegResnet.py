import GRASP.utils.registry as registry
import torch.nn as nn
from monai.networks.nets import SegResNet

@registry.MODEL.register('SegResNet')
@registry.MODEL.register_aliases('segresnet')
class Monai_SegResNet(nn.Module):
    """
    Baseline SegResNet with registry
    """
    def __init__(self, cfg):
        super().__init__()
        # MODEL misc
        in_channels = cfg.MODEL.IN_CHANNELS    
        spatial_dims = cfg.MODEL.SPATIAL_DIM
        out_channels = cfg.MODEL.OUT_CHANNELS

        # Define model
        self.model = SegResNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            upsample_mode="deconv", # unet-like
            dropout_prob=0.2, # same as monai pre-trained anatomy model
            init_filters=32, # same as monai pre-trained anatomy model
            
        )
        self._out_channels = out_channels

    @property
    def out_channels(self):
        """Return the output channels of the model."""
        return self._out_channels

    def forward(self, x):
        return self.model(x)
