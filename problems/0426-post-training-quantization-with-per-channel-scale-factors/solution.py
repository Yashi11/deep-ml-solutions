import numpy as np

def per_channel_quantize(weight: np.ndarray, bits: int = 8) -> tuple:
    """
    Perform symmetric per-channel post-training quantization.

    Args:
        weight: Weight matrix of shape (out_channels, in_features)
        bits: Target bit-width for quantization (default: 8)

    Returns:
        Tuple of (quantized_weights, scale_factors, dequantized_weights)
        - quantized_weights: int array of shape (out_channels, in_features)
        - scale_factors: float array of shape (out_channels,)
        - dequantized_weights: float array of shape (out_channels, in_features)
    """
    quantized = []
    dequantized=[]
    scales=[]
    for channel in weight:
        amax = np.max(np.abs(channel))
        qmax = (2**(bits-1))-1
        if amax==0:
            scale =1.0
        else:
            scale = amax/qmax
        current_q = np.round(channel/scale)
        quantized.append(current_q)
        scales.append(scale)
        dequantized.append(current_q*scale)
    return (np.asarray(quantized), np.asarray(scales), np.asarray(dequantized))

