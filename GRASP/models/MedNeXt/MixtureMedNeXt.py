import sys
import os
sys.path.append(os.path.abspath("./mednext"))
import torch
import torch.nn as nn
from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import create_mednext_v1
from GRASP.utils.registry import MODEL
from loguru import logger
from GRASP.utils.registry import BOTTLENECK
from monai.networks.nets import SegResNet
from GRASP.models.blocks.FuseBlock import CrossAttentionFuseBlock

@MODEL.register('MixtureMedNeXt')
@MODEL.register_aliases('mixturemednext')
class MixtureMedNeXt(nn.Module):
    """
    GRASP- MixtureMedNeXt with registry
    This is an implementation of a MedNeXt model.
    """
    def __init__(self, cfg):
        super().__init__()
        # MODEL misc
        in_channels = cfg.MODEL.IN_CHANNELS    
        out_channels = cfg.MODEL.OUT_CHANNELS
        model_id = cfg.MODEL.MedNeXt.MODEL_ID
        
        # Define model
        self.pathology_model = create_mednext_v1(
            num_input_channels=in_channels,
            num_classes=out_channels,
            model_id = model_id
        )
        
        self.anatomy_model = SegResNet(
            spatial_dims=3,
            in_channels=1,
            init_filters=32,
            dropout_prob=0.2,
            out_channels=105
        )
        self._out_channels = out_channels
        self.feature_fused_channels = ["1024_conv1", "1024_conv2"]
        self.anatomy_feature_channels = [128, 256]
        self.fuse_block = CrossAttentionFuseBlock(in_channels_list=self.feature_fused_channels, 
                                                  need_align=True, 
                                                  anatomy_channels=self.anatomy_feature_channels,
                                                  attn_version=cfg.FUSION.ATTN_VERSION
                                                  )
        for channel in self.feature_fused_channels:
            self.register_buffer(f'pathology_features_{channel}', torch.zeros(1), persistent=False)
            self.register_buffer(f'features_valid_{channel}', torch.zeros(1, dtype=torch.bool), persistent=False)
        

        for channel in self.anatomy_feature_channels:
            self.register_buffer(f'anatomy_features_{channel}', torch.zeros(1), persistent=False)
        self.register_buffer('enable_fusion', torch.tensor(False), persistent=False)
        self._register_hooks()
        
    def _get_bottleneck_features(self, name):
        def hook(model, input, output):
            channel = output.size(1)
            feature_layer = "conv1" if "conv1" in name else "conv2"
            
            if 'anatomy' in name: # anatomy -> output
                channel_str = str(channel)
                if channel in self.anatomy_feature_channels:
                    setattr(self, f'anatomy_features_{channel}', output)
               
                    if channel == 128:
                        getattr(self, f'features_valid_1024_conv1').fill_(1)
                    else:
                        getattr(self, f'features_valid_1024_conv2').fill_(1)
            else: # pathology -> output
                channel_str = f"{channel}_{feature_layer}"
                if channel_str in self.feature_fused_channels:
                    if getattr(self, f'features_valid_{channel_str}').item():
                        anatomy_channel = 128 if channel_str == "1024_conv1" else 256
                        anatomy_feat = getattr(self, f'anatomy_features_{anatomy_channel}').to(output.device)
                    if self.enable_fusion.item():
                        logger.info(f"enable fusion")
                        
                        fused = self.fuse_block(output, anatomy_feat, feature_layer)
                        setattr(self, f'pathology_features_{channel_str}', fused)
                    else:
                        setattr(self, f'pathology_features_{channel_str}', output)
                    
            return output
        return hook
    
    def _register_hooks(self):
        conv_1024_1 = BOTTLENECK['mednext-S-1024'](self.pathology_model)
        conv_1024_2 = BOTTLENECK['mednext-S-1024'](self.pathology_model, bottleneck_idx=1)
        conv_128_ana = BOTTLENECK['segresnet-128'](self.anatomy_model)
        conv_256_ana = BOTTLENECK['segresnet-256'](self.anatomy_model)
        conv_1024_1.register_forward_hook(self._get_bottleneck_features('pathology_features_1024_conv1'))
        conv_1024_2.register_forward_hook(self._get_bottleneck_features('pathology_features_1024_conv2'))
        conv_128_ana.register_forward_hook(self._get_bottleneck_features('anatomy_features_128'))
        conv_256_ana.register_forward_hook(self._get_bottleneck_features('anatomy_features_256'))
                    
                    
                    
                    
    @property
    def out_channels(self):
        """Return the output channels of the model."""
        return self._out_channels

    def forward(self, x):
        for channel in self.feature_fused_channels:
            getattr(self, f'features_valid_{channel}').zero_()
        with torch.no_grad(): 
            _ = self.anatomy_model(x[:,0:1,...]) # ct
            
        pathology_output = self.pathology_model(x)
        return pathology_output
