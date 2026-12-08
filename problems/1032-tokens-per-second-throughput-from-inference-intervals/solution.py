import numpy as np
def compute_throughput(intervals):
    """
    Compute step-wise, cumulative, and overall tokens-per-second.

    Args:
        intervals: list of (tokens_processed, elapsed_seconds) tuples.

    Returns:
        dict with keys 'step_tps', 'cumulative_tps', 'overall_tps'.
    """
    intervals = np.asarray(intervals)
    if len(intervals)==0:
        return {'step_tps': [], 'cumulative_tps': [], 'overall_tps': 0.0}
    n = len(intervals)
    step_ts = np.zeros(n)
    cumulative_tps = np.zeros(n)
    tokens_till_now = 0
    seconds_till_now = 0.0
    for i in range(len(intervals)):
        elapsed_seconds = intervals[i][1]
        tokens_processed = intervals[i][0]
        if elapsed_seconds<=0:
            raise ValueError
        if tokens_processed <0:
            raise ValueError
        step_ts[i]=np.round(tokens_processed/elapsed_seconds,2)
        tokens_till_now += tokens_processed
        seconds_till_now += elapsed_seconds
        cumulative_tps[i] = np.round(tokens_till_now/seconds_till_now,2)
    return {'step_tps': step_ts.tolist(), 'cumulative_tps': cumulative_tps.tolist(), 'overall_tps': cumulative_tps[-1]}

