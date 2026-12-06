import numpy as np

def paged_attention(
    query: np.ndarray,
    key_cache: np.ndarray,
    value_cache: np.ndarray,
    block_table: list,
    context_len: int
) -> np.ndarray:
    """
    Perform scaled dot-product attention with paged KV cache.

    Args:
        query:       (num_heads, head_dim) query for a single token
        key_cache:   (num_physical_blocks, block_size, num_heads, head_dim)
        value_cache: (num_physical_blocks, block_size, num_heads, head_dim)
        block_table: list of physical block indices (logical -> physical)
        context_len: number of valid KV tokens in the sequence

    Returns:
        (num_heads, head_dim) attention output, rounded to 4 decimal places
    """
    k_cache = []
    v_cache = []
    block_size = key_cache.shape[1]
    tokens_seen = 0

    #first get all the k and v in sequential order
    for physical_idx in block_table:
        for i in range(block_size):
            if tokens_seen==context_len:
                break
            curr_k = key_cache[physical_idx][i]
            curr_v = value_cache[physical_idx][i]
            k_cache.append(curr_k)
            v_cache.append(curr_v)
            tokens_seen +=1

    k_cache = np.asarray(k_cache)
    v_cache = np.asarray(v_cache)
    num_heads, d_k = query.shape

    attention_output = np.zeros((num_heads,d_k))

    #calculate attention_output for each attention head
    for head in range(num_heads):
        q = query[head]
        keys = k_cache[:,head,:] # k_cache.shape = (context_len, num_heads, head_dim)
        values = v_cache[:,head,:] # v_cache.shape = (context_len, num_heads, head_dim)
        scores = (keys@q)/np.sqrt(d_k)
        scores = scores-max(scores)
        exp_scores = np.exp(scores)
        weighted_attention = exp_scores/np.sum(exp_scores)
        attention_output[head] = weighted_attention@values
        
    return np.round(attention_output,4)