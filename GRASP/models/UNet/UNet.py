import GRASP.utils.registry as registry
import torch.nn as nn
from monai.networks.nets import UNet

@registry.MODEL.register('UNet')
@registry.MODEL.register_aliases('unet')
class Monai_UNet(nn.Module):
    """
    Baseline 3D UNet with registry

    This is a prototype implementation of a UNet model.

    Examples::
        from config import cfg
        from GRASP.utils.registry import MODEL

        model = MODEL['UNet'](cfg=cfg)
    """
    def __init__(self, cfg):
        super().__init__()
        # MODEL misc
        in_channels = cfg.MODEL.IN_CHANNELS    
        spatial_dims = cfg.MODEL.SPATIAL_DIM
        out_channels = cfg.MODEL.OUT_CHANNELS

        # UNet misc
        channels = cfg.MODEL.UNet.CHANNELS
        strides = cfg.MODEL.UNet.STRIDES
        num_res_units = cfg.MODEL.UNet.NUM_RES_UNITS
        norm = "instance"
    

        # Define model
        self.model = UNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            strides=strides,
            num_res_units=num_res_units,
            norm=norm,
        )
        self._out_channels = out_channels

    @property
    def out_channels(self):
        """Return the output channels of the model."""
        return self._out_channels

    def forward(self, x):
        return self.model(x)
