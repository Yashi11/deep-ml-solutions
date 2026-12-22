import numpy as np
from scipy.special import softmax

def acceptance_rate_vs_temperature(draft_logits: np.ndarray, target_logits: np.ndarray, temperatures: np.ndarray) -> list:
    """
    Compute speculative decoding expected acceptance rate at various temperatures.
    
    Args:
        draft_logits: Logits from draft model, shape (vocab_size,)
        target_logits: Logits from target model, shape (vocab_size,)
        temperatures: Array of temperature values to evaluate
    
    Returns:
        List of acceptance rates (floats rounded to 4 decimal places)
    """
    # Your code here
    acceptance_rates = []
    for temp in temperatures:
        d_logits = softmax(draft_logits/temp)
        t_logits = softmax(target_logits/temp)
        overlap = np.minimum(d_logits,t_logits)
        acceptance_rates.append(np.round(np.sum(overlap),4))
    return acceptance_rates

        
