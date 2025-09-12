import torch.nn as nn
from GRASP.models.blocks.crossattn import CrossAttentionBlock
from loguru import logger
from GRASP.models.blocks.align import AlignBlock
import re
class CrossAttentionFuseBlock(nn.Module):
    def __init__(self, in_channels_list, need_align=False, anatomy_channels=None, attn_version="v2"):
        super(CrossAttentionFuseBlock, self).__init__()
        self.in_channels_list = in_channels_list
        self.attn_blocks = {
            "v2": CrossAttentionBlock,
        }
        if attn_version not in self.attn_blocks:
            raise ValueError(f"Invalid attention version: {attn_version}. Must be one of {list(self.attn_blocks.keys())}")
        
        logger.info(f"Using attention version: {attn_version}")
        CrossAttnBlock = self.attn_blocks[attn_version]
        if anatomy_channels is not None:
            assert len(anatomy_channels) == len(in_channels_list), "The number of anatomy channels for alignment must match the number of pathology channels"
        if need_align:
            self.align_block = nn.ModuleDict()
            for pathology_channel, anatomy_channel in zip(in_channels_list, anatomy_channels):
                channel_size = int(re.match(r'^\d+', str(pathology_channel))[0])
                self.align_block[f"align_block_{pathology_channel}"] = AlignBlock(anatomy_channel, channel_size)
             
        self.cross_attention = nn.ModuleDict()
        for channel in self.in_channels_list:
            channel_size = int(re.match(r'^\d+', str(channel))[0])
            #  the bottleneck of the model/ need to be adjusted
            self.cross_attention[f"cross_attention_bottleneck_{channel}"] = CrossAttnBlock(channel_size)
       
        
    def forward(self, x_pathology, x_anatomy, feature_layer=None):
        pathology_channel = str(x_pathology.size(1))
        if feature_layer is not None:
            mapping_layer = f"cross_attention_bottleneck_{pathology_channel}_{feature_layer}"
            if hasattr(self, 'align_block'):
                feature_layer = "conv1" if "conv1" in mapping_layer else "conv2"
                aligned_anatomy = self.align_block[f"align_block_{pathology_channel}_{feature_layer}"](x_anatomy, x_pathology.shape[2:])
                x_anatomy = aligned_anatomy
        else:
            mapping_layer = f"cross_attention_bottleneck_{pathology_channel}"
            if hasattr(self, 'align_block'):
                aligned_anatomy = self.align_block[f"align_block_{pathology_channel}"](x_anatomy, x_pathology.shape[2:])
                x_anatomy = aligned_anatomy
                
        if mapping_layer not in self.cross_attention:
            raise ValueError(f"Invalid number of channels: {pathology_channel}")
        
        enhanced_ct = self.cross_attention[mapping_layer](x_pathology, x_anatomy)
    
     
        return enhanced_ct
        
        
