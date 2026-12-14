def analyze_memory_fragmentation(block_status: list) -> dict:
    """
    Analyze memory fragmentation in a block-based memory pool.

    Args:
        block_status: List of ints where 1 = allocated block, 0 = free block

    Returns:
        dict with keys:
            'utilization': float, fraction of allocated blocks
            'num_free_fragments': int, count of contiguous free regions
            'largest_free_fragment': int, size of largest contiguous free region
            'fragmentation_ratio': float, measure of free memory scatter
    """
    num_free_fragments = 0
    largest_free_fragment = 0
    allocated_blocks = 0
    seen_zero=False
    for i in block_status:
        if i==0:
            if not seen_zero:
                seen_zero=True
                curr_length = 1
                num_free_fragments +=1
            else:
                curr_length+=1
            largest_free_fragment = max(largest_free_fragment,curr_length)
        elif i==1:
            seen_zero=False
            allocated_blocks+=1
    free_blocks = len(block_status)-allocated_blocks
    if free_blocks>0:
        fragmentation_ratio = 1-(largest_free_fragment/free_blocks)
    else:
        fragmentation_ratio = 0.0
        
    return {'utilization': allocated_blocks/len(block_status), 'num_free_fragments': num_free_fragments, 'largest_free_fragment': largest_free_fragment, 'fragmentation_ratio': fragmentation_ratio}
        