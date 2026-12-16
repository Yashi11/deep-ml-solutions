import numpy as np
def evaluate_preemption(
    num_tokens_list: list,
    kv_cache_bytes_per_token: int,
    swap_bandwidth_gbps: float,
    base_flops_per_token: int,
    attn_flops_per_token_pair: int,
    compute_tflops: float
) -> dict:
    """
    Evaluate preemption strategies (swap vs recompute) for a set of requests.

    Args:
        num_tokens_list: Number of tokens processed so far for each request
        kv_cache_bytes_per_token: Bytes of KV cache stored per token
        swap_bandwidth_gbps: GPU-CPU memory bandwidth in GB/s
        base_flops_per_token: FLOPs for non-attention layers per token during recomputation
        attn_flops_per_token_pair: FLOPs for attention per token pair during recomputation
        compute_tflops: GPU compute throughput in TFLOPS

    Returns:
        Dictionary with strategies, costs, and total cost
    """
    B = kv_cache_bytes_per_token
    W = swap_bandwidth_gbps
    Fb = base_flops_per_token
    Fa = attn_flops_per_token_pair
    C = compute_tflops
    strategies = []
    swap_costs_ms = []
    recompute_costs_ms = []
    total_cost_ms = 0.0
    for r in num_tokens_list:
        swap_ms = np.round(((2*r*B)/(W*(10**9)))*1000,4)
        recompute_ms = np.round(((r*Fb + r*r*Fa)/(C*(10**12)))*1000,4)
        if swap_ms <= recompute_ms:
            strategies.append("swap")
            total_cost_ms+=swap_ms
        else:
            strategies.append("recompute")
            total_cost_ms+=recompute_ms
        swap_costs_ms.append(swap_ms)
        recompute_costs_ms.append(recompute_ms)
    
    return {'strategies': strategies, 'swap_costs_ms': swap_costs_ms, 'recompute_costs_ms': recompute_costs_ms, 'total_cost_ms': np.round(total_cost_ms,4)}
