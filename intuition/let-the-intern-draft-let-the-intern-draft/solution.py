def accept(draft, big_choice):
    # draft: the next words the small model guessed, in order, e.g. ["fox", "jumped", "on"]
    # big_choice: what the big model would write at each spot, given the draft before it; one longer than draft
    # return the words to add to the text this round
    words_to_add = []
    for i in range(min(len(draft),len(big_choice))):
        if draft[i]==big_choice[i]:
            words_to_add.append(draft[i])
        else:
            words_to_add.append(big_choice[i])
            break
    if len(words_to_add)==len(draft):
        words_to_add.append(big_choice[-1])
    return words_to_add
