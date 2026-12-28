import numpy as np

def absmax_scale(x: np.ndarray, bits: int = 8) -> float:
    """Symmetric absmax scale: max|x| / qmax, qmax=2^(bits-1)-1."""
    # Your code here
    amax = np.max(np.abs(x))
    if amax==0:
        return 1.0
    qmax = (2**(bits-1))-1
    return amax/qmax

def percentile_scale(x: np.ndarray, bits: int = 8, p: float = 99.9) -> float:
    """Symmetric percentile scale on |x|."""
    # Your code here
    if p==0.0:
        return 1.0
    qmax = (2**(bits-1))-1
    return np.percentile(np.abs(x)/qmax,p)
