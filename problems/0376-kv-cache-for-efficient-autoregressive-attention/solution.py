import numpy as np

def kv_cache_attention_step(x_new: np.ndarray, W_Q: np.ndarray, W_K: np.ndarray, W_V: np.ndarray, cache: tuple) -> tuple:
    """
    Perform a single attention step with KV caching.
    
    Args:
        x_new: New token embedding, shape (d_model,)
        W_Q: Query projection matrix, shape (d_model, d_k)
        W_K: Key projection matrix, shape (d_model, d_k)
        W_V: Value projection matrix, shape (d_model, d_v)
        cache: Tuple (K_cache, V_cache) or None if first step
    
    Returns:
        Tuple (output, updated_cache)
    """
    x_new = np.asarray(x_new).reshape(-1,1)
    q = x_new.T@W_Q
    k = x_new.T@W_K
    v = x_new.T@W_V

    if cache is None:
        k_cache = k
        v_cache = v
    else:
        k_cache = np.vstack([cache[0],k])
        v_cache = np.vstack([cache[1],v])
    
    d_k = W_K.shape[1]
    scores = np.zeros(len(k_cache))

    for i in range(len(k_cache)):
        scores[i] = q[0]@k_cache[i]

    scores = scores/np.sqrt(d_k)
    scores = scores - max(scores)
    exp_scores = np.exp(scores)
    attention_weights = exp_scores/np.sum(exp_scores)

    output = np.zeros(W_V.shape[1])
    for i in range(len(v_cache)):
        output += attention_weights[i]*v_cache[i]
    return output,(k_cache,v_cache)

