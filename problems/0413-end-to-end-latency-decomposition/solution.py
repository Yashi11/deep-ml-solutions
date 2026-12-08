import numpy as np

def decompose_latency(stage_latencies: dict, percentiles: list) -> dict:
    """
    Decompose end-to-end inference latency into component stages.
    
    Args:
        stage_latencies: dict mapping stage name -> np.ndarray of latency measurements (ms)
        percentiles: list of percentile values to compute (e.g., [50, 95, 99])
    
    Returns:
        Dictionary with keys: 'e2e_mean', 'e2e_percentiles', 'stage_stats',
                               'bottleneck', 'stage_pct'
    """
    n = len(stage_latencies[list(stage_latencies.keys())[0]])
    e2e_latencies = np.zeros(n)
    stage_stats = {}
    bottleneck = ""
    bottleneck_latency = 0.0
    for key in stage_latencies:
        e2e_latencies = e2e_latencies + stage_latencies[key]
        stage_mean = np.round(np.mean(stage_latencies[key]),2)
        if stage_mean>bottleneck_latency:
            bottleneck = key
            bottleneck_latency = stage_mean
        stage_std = np.round(np.std(stage_latencies[key]),2)
        stage_stats[key]={'mean':stage_mean,'std':stage_std,'percentiles': {50: np.round(np.percentile(stage_latencies[key],50),2), 95: np.round(np.percentile(stage_latencies[key],95),2), 99: np.round(np.percentile(stage_latencies[key],99),2)}}
    
    e2e_mean = np.round(np.mean(e2e_latencies),2)
    e2e_percentiles_50 = np.round(np.percentile(e2e_latencies,50),2)
    e2e_percentiles_95 = np.round(np.percentile(e2e_latencies,95),2)
    e2e_percentiles_99 = np.round(np.percentile(e2e_latencies,99),2)

    stage_pct = {}
    for key in stage_latencies:
        stage_pct[key]=np.round((stage_stats[key]['mean']/e2e_mean)*100,2)
    

    return {'e2e_mean': e2e_mean, 'e2e_percentiles': {50: e2e_percentiles_50, 95: e2e_percentiles_95, 99: e2e_percentiles_99}, 'stage_stats': stage_stats,'bottleneck': bottleneck, 'stage_pct': stage_pct}