from monai.networks.blocks import TransformerBlock
from monai.networks.blocks import ChannelSELayer
import torch
import torch.nn as nn


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.norm = nn.BatchNorm3d(2)
        self.conv = nn.Conv3d(2, 1, kernel_size=kernel_size, padding=kernel_size//2)
        self.sigmoid = nn.Sigmoid()
        self.gamma = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        # Compute spatial attention weights
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        
        spatial = torch.cat([avg_pool, max_pool], dim=1)
        spatial = self.norm(spatial)
        spatial = self.conv(spatial)
        attention_weights = self.sigmoid(spatial)
        return x * attention_weights + x
    
class CrossAttentionBlock(nn.Module):
    """
    Q: Pathology features
    K, V: Anatomy features
    """
    def __init__(self, in_channels, dropout_rate=0.1):
        super().__init__()
        
        # pathlogy channels
        self.in_channels = in_channels
        # 1. Spatial attention
        self.spatial_attention = SpatialAttention(kernel_size=3)
        # 2. Channel attention
        self.se_block = ChannelSELayer(spatial_dims=3, in_channels=in_channels, add_residual=True)
        
        # 3. self + Cross attention + ffn
        self.attn = TransformerBlock(
            hidden_size=in_channels,
            num_heads=8,
            mlp_dim=in_channels * 4,
            qkv_bias=False,
            with_cross_attention=True,
            use_flash_attention=True,
            dropout_rate=dropout_rate
        )
        self.fusion_weight = nn.Parameter(torch.ones(1) * 0.5)
       
        
    def forward(self, q_feat, k_feat):
        q_feat = self.spatial_attention(q_feat)
        q_feat = self.se_block(q_feat)
        k_feat = self.spatial_attention(k_feat)
        k_feat = self.se_block(k_feat)
        q = q_feat.flatten(2).transpose(1, 2)
        k = k_feat.flatten(2).transpose(1, 2)
        out = self.attn(q, k)
        out = out.transpose(1, 2).reshape_as(q_feat)
        
        fusion_weight = torch.sigmoid(self.fusion_weight)
        final_output = fusion_weight * out + (1- fusion_weight) * q_feat
        return final_output
    