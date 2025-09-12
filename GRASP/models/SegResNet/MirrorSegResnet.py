import GRASP.utils.registry as registry
import torch.nn as nn
import torch
from monai.networks.nets import SegResNet
from GRASP.models.blocks.FuseBlock import CrossAttentionFuseBlock
from GRASP.utils.registry import BOTTLENECK
@registry.MODEL.register('MirrorSegResnet')
@registry.MODEL.register_aliases('mirrorsegresnet')
class MirrorSegResnet(nn.Module):
    """
    MirrorSegResnet with registry
    """
    def __init__(self, cfg):
        super().__init__()
        
        
        # Define model for pathology
        self.pathology_model = SegResNet(
            spatial_dims=3,
            in_channels=cfg.MODEL.IN_CHANNELS,
            out_channels=cfg.MODEL.OUT_CHANNELS,
            upsample_mode="deconv", # unet-like
            dropout_prob=0.2, # same as monai pre-trained anatomy model
            init_filters=32, # same as monai pre-trained anatomy model
            
        )
        
        # Define model for anatomy, this one should be frozen see Atlas UNet settings.
        self.anatomy_model = SegResNet(
            spatial_dims=3,
            in_channels=1,
            init_filters=32,
            dropout_prob=0.2,
            out_channels=105
        )
        
        self._out_channels = 2
       
        
        self.feature_fused_channels = ["128_conv1", "256_conv2"]

        # mediate between anatomy and pathology
        self.fuse_block = CrossAttentionFuseBlock(in_channels_list=self.feature_fused_channels, 
                                                  attn_version=cfg.FUSION.ATTN_VERSION
                                                  )
        for channel in self.feature_fused_channels:
            self.register_buffer(f'anatomy_features_{channel}', torch.zeros(1), persistent=False)
            self.register_buffer(f'pathology_features_{channel}', torch.zeros(1), persistent=False)
            self.register_buffer(f'features_valid_{channel}', torch.zeros(1, dtype=torch.bool), persistent=False)
            
        self.register_buffer('enable_fusion', torch.tensor(False), persistent=False)

        self._register_hooks()
        
    def _get_bottleneck_features(self, name):
        def hook(model, input, output):
            channel_size = output.size(1)
            feature_layer = "conv1" if "conv1" in name else "conv2"
            channel = f"{channel_size}_{feature_layer}"
            if channel not in self.feature_fused_channels:
                return output
            if 'anatomy' in name: # anatomy -> output
                setattr(self, f'anatomy_features_{channel}', output)
                getattr(self, f'features_valid_{channel}').fill_(1)
            else: # pathology -> output
                if getattr(self, f'features_valid_{channel}').item():
                    anatomy_feat = getattr(self, f'anatomy_features_{channel}').to(output.device)
                   
                    # Key fused features logic
                    if self.enable_fusion.item():
                        fused = self.fuse_block(output, anatomy_feat, feature_layer)
                        setattr(self, f'pathology_features_{channel}', fused)
                    else:
                        setattr(self, f'pathology_features_{channel}', output)
                        
                else:
                    setattr(self,f'pathology_features_{channel}',output)
                    
            return output
        return hook
    
    def _register_hooks(self):
        conv_128_pa = BOTTLENECK['segresnet-128'](self.pathology_model)
        conv_256_pa = BOTTLENECK['segresnet-256'](self.pathology_model)
        conv_128_ana = BOTTLENECK['segresnet-128'](self.anatomy_model)
        conv_256_ana = BOTTLENECK['segresnet-256'](self.anatomy_model)
        
        conv_128_pa.register_forward_hook(self._get_bottleneck_features('pathology_features_128_conv1'))
        conv_256_pa.register_forward_hook(self._get_bottleneck_features('pathology_features_256_conv2'))
        conv_128_ana.register_forward_hook(self._get_bottleneck_features('anatomy_features_128_conv1'))
        conv_256_ana.register_forward_hook(self._get_bottleneck_features('anatomy_features_256_conv2'))
       
            
            

    @property
    def out_channels(self):
        """Return the output channels of the model."""
        return self._out_channels

    def forward(self, x):
        # get anatomy feeatures with no grad
        with torch.no_grad(): 
            _ = self.anatomy_model(x[:,0:1,...]) # ct
            
        pathology_output = self.pathology_model(x)
        return pathology_output


