def classify_bottlenck(intensity: float, ridge_point: float) -> str:
     if intensity<ridge_point:
        return 'memory-bound'
     else:
        return 'compute-bound'

def classify_llm_phases(num_params: int, sequence_length: int, batch_size: int, bytes_per_param: int, peak_flops: float, peak_bandwidth: float) -> dict:
    """
    Analyze prefill and decode phases of LLM inference using the Roofline Model.

    Args:
        num_params: Total number of model parameters
        sequence_length: Number of input tokens processed during prefill
        batch_size: Number of sequences processed in parallel during decode
        bytes_per_param: Memory footprint per parameter (e.g., 2 for FP16)
        peak_flops: Hardware peak compute throughput (FLOP/s)
        peak_bandwidth: Hardware peak memory bandwidth (bytes/s)

    Returns:
        Dictionary containing ridge_point and analysis dicts for 'prefill' and 'decode',
        each with total_flops, memory_bytes, arithmetic_intensity, bottleneck,
        achieved_flops, and utilization_percent.
    """
    ridge_point = peak_flops/peak_bandwidth
    memory_bytes = num_params*bytes_per_param
    # prefil 
    p_total_flops = 2*num_params*sequence_length
    p_i = p_total_flops/memory_bytes
    p_bottleneck = classify_bottlenck(p_i,ridge_point)
    p_achieved_flops = min(peak_flops,peak_bandwidth*p_i)
    p_utilization_percent = (p_achieved_flops/peak_flops)*100
    # decode
    d_total_flops = 2*num_params*batch_size
    d_i = d_total_flops/memory_bytes
    d_bottleneck = classify_bottlenck(d_i,ridge_point)
    d_achieved_flops = min(peak_flops,peak_bandwidth*d_i)
    d_utilization_percent = (d_achieved_flops/peak_flops)*100

    return {'ridge_point': ridge_point, 'prefill': {'total_flops': p_total_flops, 'memory_bytes': memory_bytes, 'arithmetic_intensity': p_i, 'bottleneck': p_bottleneck, 'achieved_flops': p_achieved_flops, 'utilization_percent': p_utilization_percent}, 'decode': {'total_flops': d_total_flops, 'memory_bytes': memory_bytes, 'arithmetic_intensity': d_i, 'bottleneck': d_bottleneck, 'achieved_flops': d_achieved_flops, 'utilization_percent': d_utilization_percent}}