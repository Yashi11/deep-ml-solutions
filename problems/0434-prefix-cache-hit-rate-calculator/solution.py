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
        i = 0
        final_tokens = 0
        for cache_i in cache:
            tmp_tokens = 0
            for i in range(min(len(prompt),len(cache_i))):
                if prompt[i] == cache_i[i]:
                    tmp_tokens +=1
                else:
                    tmp_tokens = 0
                    break
            final_tokens = max(final_tokens,tmp_tokens)
        cache_tokens += final_tokens
    hit_rate = cache_tokens/total_tokens
    return {'hit_rate': np.round(hit_rate,4), 'cached_tokens': cache_tokens, 'total_tokens': total_tokens}

