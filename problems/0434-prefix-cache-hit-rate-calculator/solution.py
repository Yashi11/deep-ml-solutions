import numpy as np

def prefix_cache_hit_rate(prompts: list, cache: list) -> dict:
    """
    Calculate the prefix cache hit rate for a batch of tokenized prompts.

    Args:
        prompts: List of tokenized prompts (list of list of ints).
        cache: List of cached prefixes (list of list of ints).

    Returns:
        Dictionary with 'hit_rate', 'cached_tokens', and 'total_tokens'.
    """
    # Your code here
    total_tokens = 0
    cache_tokens = 0

    for prompt in prompts:
        total_tokens +=len(prompt)
        longest_match = 0
        final_tokens = 0
        for cached_prefix in cache:
            prefix_len = len(cached_prefix)
            if (prefix_len <=len(prompt) and prompt[:prefix_len]==cached_prefix):
                longest_match = max(longest_match,prefix_len)
        cache_tokens += longest_match
    if total_tokens==0:
        hit_rate = 0.0
    else:
        hit_rate = cache_tokens/total_tokens
    return {'hit_rate': np.round(hit_rate,4), 'cached_tokens': cache_tokens, 'total_tokens': total_tokens}

