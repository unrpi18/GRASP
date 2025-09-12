import GRASP.utils.registry as registry
import torch.nn as nn
import torch
from GRASP.utils.registry import BOTTLENECK
from monai.networks.nets import UNet, SegResNet
import torch.nn.functional as F
from GRASP.models.blocks.FuseBlock import CrossAttentionFuseBlock
@registry.MODEL.register('MixtureUNet')
@registry.MODEL.register_aliases('mixtureunet')
class MixtureUNet(nn.Module):
    """
    GRASP- MixtureUNet with registry
    """
    def __init__(self, cfg):
        super().__init__()

        # Define model for pathology
        self.pathology_model = UNet(
            spatial_dims=3,
            in_channels=cfg.MODEL.IN_CHANNELS, # ct + pet
            out_channels=2,
            channels=(32,64,128,256,512,1024),
            strides=(2,2,2,2,2),
            num_res_units=2,
            norm="instance",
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
       
        self.feature_fused_channels = [512,1024]
        self.anatomy_feature_channels = [128,256]
        # mediate between anatomy and pathology
        self.fuse_block = CrossAttentionFuseBlock(in_channels_list=self.feature_fused_channels, 
                                                  need_align=True, 
                                                  anatomy_channels=self.anatomy_feature_channels,
                                                  attn_version=cfg.FUSION.ATTN_VERSION
                                                  )
        for channel in self.feature_fused_channels:
            self.register_buffer(f'pathology_features_{channel}', torch.zeros(1), persistent=False)
            self.register_buffer(f'features_valid_{channel}', torch.zeros(1, dtype=torch.bool), persistent=False)
            self.register_buffer(f'fusion_similarity_{channel}', torch.zeros(1), persistent=False)

        for channel in self.anatomy_feature_channels:
            self.register_buffer(f'anatomy_features_{channel}', torch.zeros(1), persistent=False)
        
        self.register_buffer('enable_fusion', torch.tensor(False), persistent=False)
        
        
        self._register_hooks()
        
    def _get_bottleneck_features(self, name):
        def hook(model, input, output):
            channel = output.size(1)
            if channel not in self.feature_fused_channels and channel not in self.anatomy_feature_channels:
                return output
            if 'anatomy' in name: # anatomy -> output
                setattr(self, f'anatomy_features_{channel}', output)
                if channel == 128:
                    getattr(self, f'features_valid_{512}').fill_(1)
                else:
                    getattr(self, f'features_valid_{1024}').fill_(1)
            else: # pathology -> output
                if getattr(self, f'features_valid_{channel}').item():
                    if channel == 512:
                        # 1. zip(512,128)
                        # 2. zip(1024,256)
                        anatomy_feat = getattr(self, f'anatomy_features_{128}').to(output.device)
                    else:
                        anatomy_feat = getattr(self, f'anatomy_features_{256}').to(output.device)
                
                    # Key fused features logic
                    if self.enable_fusion.item():        
                        fused = self.fuse_block(output, anatomy_feat)
                        setattr(self, f'pathology_features_{channel}', fused)
                    else:
                        setattr(self, f'pathology_features_{channel}', output)
                
                    # 2. compute the original pathology similarity vs. fused pathology features
                    fusion_sim = F.cosine_similarity(
                        output.reshape(output.size(0), -1),
                        getattr(self, f'pathology_features_{channel}').reshape(
                            getattr(self, f'pathology_features_{channel}').size(0), 
                            -1
                        ),
                        dim=1
                    ).mean()
                    getattr(self, f'fusion_similarity_{channel}').copy_(fusion_sim)
                    
                    return getattr(self, f'pathology_features_{channel}')
                else:
                    setattr(self,f'pathology_features_{channel}',output)
                    
            return output
        return hook
    
    def _register_hooks(self):
        conv_512 = BOTTLENECK['unet-512'](self.pathology_model)
        conv_1024 = BOTTLENECK['unet-1024'](self.pathology_model)
        conv_512.register_forward_hook(self._get_bottleneck_features('pathology_features_512'))
        conv_1024.register_forward_hook(self._get_bottleneck_features('pathology_features_1024'))
        
        conv_128_ana = BOTTLENECK['segresnet-128'](self.anatomy_model)
        conv_256_ana = BOTTLENECK['segresnet-256'](self.anatomy_model)
        conv_128_ana.register_forward_hook(self._get_bottleneck_features('anatomy_features_128'))
        conv_256_ana.register_forward_hook(self._get_bottleneck_features('anatomy_features_256'))
        
       
            
            

    @property
    def out_channels(self):
        """Return the output channels of the model."""
        return self._out_channels

    def forward(self, x):
        # clear the features-> move to the lightning on_train_epoch_end
        with torch.no_grad(): 
            _ = self.anatomy_model(x[:,0:1,...]) # ct
            
        pathology_output = self.pathology_model(x)
        return pathology_output
