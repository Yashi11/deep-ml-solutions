def roofline_analysis(peak_gflops: float, peak_bandwidth_gbs: float, operations: list) -> dict:
    """
    Perform Roofline Model analysis for GPU operations.

    Args:
        peak_gflops: Peak compute throughput in GFLOPS
        peak_bandwidth_gbs: Peak memory bandwidth in GB/s
        operations: List of dicts with keys 'name', 'flops', 'bytes'

    Returns:
        Dict with 'ridge_point' and 'operations' list containing
        per-operation analysis results.
    """
    # ridge point = peak_gflops/peak_bandwidth_gbs
    ridge_point = peak_gflops/peak_bandwidth_gbs
    # if ops/bytes >= ridge_point -> compute bound else memory bound
    # attainable flops = min(peak_gflops,I*peak_bandwidth_gbs)
    # efficiency = (attainable flops/peak_gflops)*100
    n = len(operations)
    op_ans = []
    for i in range(len(operations)):
        flops = operations[i]['flops']
        bytes_ = operations[i]['bytes']
        op_ans.append({})
        op_ans[i]['name'] = operations[i]['name']
        op_ans[i]['operational_intensity'] = flops/bytes_
        op_ans[i]['attainable_gflops'] = min(peak_gflops,op_ans[i]['operational_intensity']*peak_bandwidth_gbs)
        if op_ans[i]['operational_intensity']>= ridge_point:
            op_ans[i]['bottleneck'] = 'compute-bound'
        else:
            op_ans[i]['bottleneck'] = 'memory-bound'
        op_ans[i]['efficiency'] = (op_ans[i]['attainable_gflops']/peak_gflops)*100
    
    return {'ridge_point': ridge_point, 'operations': op_ans}