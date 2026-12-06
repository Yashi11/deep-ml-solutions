import numpy as np
def estimate_kv_cache_size(model_config: dict, batch_size: int, seq_len: int) -> dict:
    """
    Estimate the KV cache memory footprint for a Transformer model.

    Args:
        model_config: Dictionary with model architecture parameters
        batch_size: Number of sequences in the batch
        seq_len: Number of cached tokens

    Returns:
        Dictionary with cache size estimates
    """
    # Your code here
    if model_config['hidden_size'] % model_config['num_attention_heads'] != 0:
        raise ValueError("hidden_size must be divisible by num_attention_heads")

    if 'num_kv_heads' not in model_config.keys():
        model_config['num_kv_heads']=model_config['num_attention_heads']

    d_head = model_config['hidden_size']//model_config['num_attention_heads']

    kv_cache_elements = model_config['num_layers']*2*model_config['num_kv_heads']*d_head*batch_size*seq_len

    kv_cache_size_bytes = kv_cache_elements*model_config['dtype_bytes']

    kv_cache_size_mb = kv_cache_size_bytes/(1024**2)

    per_layer_size_mb = kv_cache_size_mb/model_config['num_layers']

    per_token_size_kb = kv_cache_size_bytes/(seq_len*batch_size*1024)

    return {'kv_cache_elements': kv_cache_elements, 'kv_cache_size_bytes': kv_cache_size_bytes, 'kv_cache_size_mb': np.round(kv_cache_size_mb,4), 'per_layer_size_mb': np.round(per_layer_size_mb,4), 'per_token_size_kb':np.round( per_token_size_kb,4)}