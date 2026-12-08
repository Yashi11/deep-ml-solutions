def gpu_ops_byte_ratio(gpu_specs: dict) -> dict:
    """
    Compute the ops:byte ratio (ridge point) for each precision
    format from GPU hardware specifications.

    Args:
        gpu_specs: Dictionary with keys:
            - 'compute_tflops': dict mapping precision name -> peak TFLOPS
            - 'memory_bandwidth_gbps': float, peak memory bandwidth in GB/s

    Returns:
        Dictionary mapping each precision name to its ops:byte ratio
        (FLOPs per byte), rounded to 2 decimal places.
    """
    ans = {}
    memory_bw = gpu_specs['memory_bandwidth_gbps']
    for key in gpu_specs['compute_tflops']:
        ans[key]= (gpu_specs['compute_tflops'][key]*1000)/memory_bw
    return ans