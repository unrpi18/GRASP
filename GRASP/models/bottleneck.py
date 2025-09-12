import GRASP.utils.registry as registry
from monai.networks.layers import SkipConnection

@registry.BOTTLENECK.register('unet-512')
def unet_bottleneck_512(model, residual=True):
    """
    256 -> 512
    bottleneck: 1x512x3x3x3 shape
    """
    for i, layer in enumerate(model.model):
            if i == 1 and isinstance(layer, SkipConnection):
                if residual:
                    return layer.submodule[1].submodule[1].submodule[1].submodule[0].conv.unit0.conv
                else:
                    return layer.submodule[1].submodule[1].submodule[1].submodule[0].conv
        
@registry.BOTTLENECK.register('unet-1024')
def unet_bottleneck_1024(model, residual=True):
    """
    512 -> 1024
    bottleneck: 1x1024x3x3x3 shape
    """
    for i, layer in enumerate(model.model):
        if i == 1 and isinstance(layer, SkipConnection):
            nof_strides = len(model.strides)
            return get_last_conv(layer, strides=nof_strides, residual=residual)
    
@registry.BOTTLENECK.register('mednext-L-4096')
def mednext_bottleneck_4096(model):
    return model.bottleneck[7].conv2

@registry.BOTTLENECK.register('mednext-S-1024')
def mednext_bottleneck_1024(model, bottleneck_idx=0):
    # input: [1,2, 96, 96, 96] -> output: [1, 1024,6,6,6]
    return model.bottleneck[bottleneck_idx].conv2


@registry.BOTTLENECK.register('segresnet-64')
def segresnet_bottleneck_64(model):
    # Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False)
    # 1x 128x24x24x24 shape
    return model.down_layers[-3][0].conv

@registry.BOTTLENECK.register('segresnet-128')
def segresnet_bottleneck_128(model):
    # Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False)
    # 1x 128x24x24x24 shape
    return model.down_layers[-2][0].conv

@registry.BOTTLENECK.register('segresnet-256')
def segresnet_bottleneck_256(model):
    # 1x256x12x12x12 shape
    # Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False)
    return model.down_layers[-1][0].conv


def get_last_conv(layer,strides,residual=True):
    """
    Dynamically construct the path to the last convolution layer
    and evaluate it to access the target Conv3d layer.

    Args:
        layer: The input SkipConnection layer.
        strides: The number of strides (depth of traversal).
    Returns:
        The last Conv3d layer.
    """
    #submodule[1] -> submodule[1] -> ...
    path = "layer"
    for _ in range(strides - 1):
        path += ".submodule[1]"
    if residual:
        path += ".submodule.conv.unit0.conv"  
    else:
        path += ".submodule.conv"
    
    result = eval(path)
    return result
