import numpy as np

def speculative_decode(draft_probs, target_probs, draft_tokens, random_coins):
    """
    Simulate one round of speculative decoding.
    
    Args:
        draft_probs: List of K numpy arrays, each a probability distribution over vocabulary
        target_probs: List of K+1 numpy arrays, each a probability distribution over vocabulary
        draft_tokens: List of K token indices proposed by the draft model
        random_coins: List of K floats in [0,1) for acceptance decisions
    
    Returns:
        Dictionary with keys:
            - 'accepted_tokens': list of int token indices
            - 'num_generated': int total tokens produced
            - 'acceptance_rate': float fraction of draft tokens accepted (rounded to 4 decimals)
    """
    draft_probs = np.asarray(draft_probs,dtype=float)
    target_probs = np.asarray(target_probs,dtype=float)

    num_generated = 0
    num_accepted = 0
    accepted_tokens = []
    k = draft_probs.shape[0]
    for i in range(k):
        d_token = draft_probs[i][draft_tokens[i]]
        t_token = target_probs[i][draft_tokens[i]]
    
        if random_coins[i]<min(1,t_token/d_token):
            # token is accepted
            accepted_tokens.append(draft_tokens[i])
            num_generated +=1
            num_accepted +=1
        else:
            # token is rejected
            adjusted_probs = target_probs[i]-draft_probs[i]
            adjusted_probs = np.asarray([max(ele,0) for ele in adjusted_probs])
            normalized_probs = adjusted_probs/np.sum(adjusted_probs)
            replacement_token = np.argmax(normalized_probs)
            accepted_tokens.append(replacement_token)
            num_generated+=1
            break
    if num_accepted==k:
        next_token = np.argmax(target_probs[k])
        num_generated +=1
        accepted_tokens.append(next_token)

    return {'accepted_tokens': accepted_tokens, 'num_generated': num_generated, 'acceptance_rate': np.round(num_accepted/k,4)}

