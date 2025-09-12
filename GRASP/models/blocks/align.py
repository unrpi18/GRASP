import torch.nn as nn


class AlignBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.channel_align = nn.Conv3d(in_channels, out_channels, 
                             kernel_size=1, bias=False)
       

    def forward(self, anatomy_features, pathology_spatial_shape):
        anatomy_features = self.channel_align(anatomy_features)
        anatomy_features = nn.AdaptiveAvgPool3d(pathology_spatial_shape)(anatomy_features)
        return anatomy_features
    