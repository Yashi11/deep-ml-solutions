import numpy as np
def ngram_speculation(token_ids: list[int], n: int, context: tuple[int, ...], k: int) -> list[tuple[int, float]]:
    """
    Build an n-gram speculation dictionary from token_ids and look up
    the top-k most probable next tokens for the given context.
    
    Args:
        token_ids: List of integer token IDs representing the sequence history
        n: The n-gram order (e.g., 3 means trigrams: 2-token prefix + 1 next token)
        context: A tuple of (n-1) token IDs to use as the lookup prefix
        k: Number of top candidates to return
    
    Returns:
        A list of (token_id, probability) tuples, sorted by probability descending,
        then by token_id ascending for ties. Returns empty list if context not found.
    """
    # Your code here
    tmp = len(token_ids)-len(context)-1
    token_freq={}
    i=0
    while i<=tmp:
        substring = token_ids[i:min(i+len(context),len(token_ids)-1)]
        if tuple(substring)==context:
            token = token_ids[i+len(context)]
            if token in token_freq.keys():
                token_freq[token]+=1
            else:
                token_freq[token]=1
        i+=1
    if not token_freq or k<=0:
        return []

    total = sum(token_freq.values())
    ranked = sorted(
        token_freq.items(),
        key=lambda item: (-item[1], item[0]),
    )

    return [
        (key, round(value / total, 4))
        for key, value in ranked[:k]
    ]
    