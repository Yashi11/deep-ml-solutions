import numpy as np

def eagle_draft_forward(
    hidden_state: np.ndarray,
    token_id: int,
    embed_matrix: np.ndarray,
    fc_fuse_weight: np.ndarray,
    fc_fuse_bias: np.ndarray,
    draft_head_weight: np.ndarray,
    draft_head_bias: np.ndarray,
    lm_head_weight: np.ndarray,
    num_draft_tokens: int = 3
) -> list:
    """
    Generate draft tokens using an EAGLE-style draft model.
    
    Args:
        hidden_state: Last hidden state from target model, shape (d,)
        token_id: Last accepted token ID
        embed_matrix: Token embedding matrix, shape (vocab_size, d)
        fc_fuse_weight: Fusion layer weight, shape (d, 2*d)
        fc_fuse_bias: Fusion layer bias, shape (d,)
        draft_head_weight: Draft head weight, shape (d, d)
        draft_head_bias: Draft head bias, shape (d,)
        lm_head_weight: LM head projection, shape (vocab_size, d)
        num_draft_tokens: Number of draft tokens to generate
    
    Returns:
        List of draft token IDs
    """
    current_token = token_id
    tokens_generated=[]
    while num_draft_tokens:
        embedding_token = embed_matrix[current_token]
        input = np.concatenate((hidden_state,embedding_token))
        # Apply ReLU after both layers. In NumPy, np.maximum(0, x) sets negative entries to zero.
        fusion_layer_output = np.maximum(0,fc_fuse_weight@input + fc_fuse_bias)
        draft_head_layer_output =  np.maximum(0,draft_head_weight@fusion_layer_output + draft_head_bias)
        output_logits = lm_head_weight@draft_head_layer_output
        next_token = np.argmax(output_logits)
        tokens_generated.append(next_token)
        # set next_token to current_token and draft_head_output to hidden state for next round
        current_token = next_token
        hidden_state = draft_head_layer_output
        num_draft_tokens-=1
    return tokens_generated

