import numpy as np
def asr_parallel_rtf(audio_duration: float, chunk_times: list, num_workers: int) -> dict:
    """
    Calculate ASR Real-Time Factor metrics for parallel chunk transcription.
    
    Args:
        audio_duration: Total audio duration in seconds
        chunk_times: List of processing times (seconds) for each audio chunk
        num_workers: Number of parallel transcription workers
    
    Returns:
        Dictionary with 'sequential_rtf', 'parallel_rtf', 'speedup', and 'is_realtime'
    """
    chunk_times = np.asarray(chunk_times)
    time_seq = np.sum(chunk_times)
    sequential_rtf = time_seq/audio_duration
    time_parallel = 0.0
    for i in range(0,len(chunk_times),num_workers):
        time_parallel+=np.max(chunk_times[i:i+num_workers])
    parallel_rtf = time_parallel/audio_duration
    speedup = time_seq/time_parallel
    is_realtime = (parallel_rtf<1.0)
    return {'sequential_rtf': np.round(sequential_rtf,4), 'parallel_rtf': np.round(parallel_rtf,4), 'speedup': np.round(speedup,4), 'is_realtime': is_realtime}