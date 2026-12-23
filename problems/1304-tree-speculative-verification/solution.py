def tree_speculative_verify(draft_tokens, parents, target_next):
    """
    Walk a draft tree and return the accepted token id path (root excluded).
    """
    children = [[] for _ in parents]

    for node, parent in enumerate(parents):
        if parent == -1:
            root = node
        else:
            children[parent].append(node)

    accepted = []
    current = root

    while True:
        wanted = target_next[current]

        for child in children[current]:
            if draft_tokens[child] == wanted:
                accepted.append(draft_tokens[child])
                current = child
                break
        else:
            return accepted
