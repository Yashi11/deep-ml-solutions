import numpy as np

def sliding_kv_cache_update(cache_k, cache_v, current_len, new_k, new_v, window_size):
    """
    Update a pre-allocated sliding-window KV cache and produce the causal mask
    for the new queries against the updated cache.

    Args:
        cache_k, cache_v: nested lists / arrays of shape
            (batch, num_heads, window_size, head_dim).
        current_len: int, number of valid entries currently in the cache (<= window_size).
        new_k, new_v: nested lists / arrays of shape
            (batch, num_heads, new_len, head_dim).
        window_size: int, maximum cache length.

    Returns:
        dict with keys 'cache_k', 'cache_v', 'current_len', 'mask'.
    """
    import numpy as np

    # Copy so the caller's caches are not modified
    updated_k = np.array(cache_k, dtype=float, copy=True)
    updated_v = np.array(cache_v, dtype=float, copy=True)

    new_k = np.asarray(new_k, dtype=float)
    new_v = np.asarray(new_v, dtype=float)

    new_len = new_k.shape[2]

    # Only positions before current_len contain valid old tokens
    valid_k = updated_k[:, :, :current_len, :]
    valid_v = updated_v[:, :, :current_len, :]

    # Add the new tokens in chronological order
    combined_k = np.concatenate((valid_k, new_k), axis=2)
    combined_v = np.concatenate((valid_v, new_v), axis=2)

    # Drop the oldest tokens if the window overflows
    first_kept = max(0, current_len + new_len - window_size)
    kept_k = combined_k[:, :, first_kept:, :]
    kept_v = combined_v[:, :, first_kept:, :]

    updated_len = min(current_len + new_len, window_size)

    # Write valid tokens to the front; leave the remaining slots unchanged
    updated_k[:, :, :updated_len, :] = kept_k
    updated_v[:, :, :updated_len, :] = kept_v

    # One row per new query; one column per valid cached token
    query_positions = np.maximum(
        updated_len - new_len + np.arange(new_len),
        0
    )
    key_positions = np.arange(updated_len)

    mask = (
        key_positions[None, :] <= query_positions[:, None]
    ).astype(int)

    return {
        'cache_k': updated_k.tolist(),
        'cache_v': updated_v.tolist(),
        'current_len': int(updated_len),
        'mask': mask.tolist()
    }