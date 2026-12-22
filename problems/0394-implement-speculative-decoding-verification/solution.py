import numpy as np

def speculative_decode_verify(draft_tokens: list, draft_probs: list, target_probs: list, coin_flips: list, resample_coin: float) -> list:
    """
    Verify draft tokens using speculative decoding.
    
    Args:
        draft_tokens: List of K drafted token indices
        draft_probs: K x V array, draft model distributions at each position
        target_probs: K x V array, target model distributions at each position
        coin_flips: K random values in [0,1) for acceptance decisions
        resample_coin: Random value in [0,1) for resampling on rejection
    
    Returns:
        List of accepted/resampled token indices
    """
    draft_probs = np.asarray(draft_probs,dtype=float)
    target_probs = np.asarray(target_probs, dtype=float)
    accepted_tokens = []

    k = draft_probs.shape[0]
    for i in range(k):
        d_token = draft_probs[i][draft_tokens[i]]
        t_token = target_probs[i][draft_tokens[i]]

        if coin_flips[i]<min(1,t_token/d_token):
            # token is accepted
            accepted_tokens.append(draft_tokens[i])
        else:
            # token is rejected
            adjusted_probs = target_probs[i]-draft_probs[i]
            adjusted_probs = np.asarray([max(0,ele) for ele in adjusted_probs])
            normalized_probs = adjusted_probs/np.sum(adjusted_probs)
            cumm_sum=0.0
            for i in range(len(normalized_probs)):
                cumm_sum+=normalized_probs[i]
                if cumm_sum>=resample_coin:
                    accepted_tokens.append(i)
                    break
            break
    return accepted_tokens
