import re
from functools import lru_cache
import numpy as np

def normalize_text(s):
    norm_s = ""
    s = s.lower()
    for c in s:
        if c in ('.',',','!','?',';','\"','\''):
            pass
        else:
            norm_s += c
    return " ".join(norm_s.split())



def edit_ops(ref_words, hyp_words):
    # TODO: (substitutions, deletions, insertions) from a Levenshtein alignment
    ref = ref_words
    hyp = hyp_words
    @lru_cache(None)
    def solve(i, j):
        if i == len(ref):
            return (0, 0, len(hyp) - j)  # Insert remaining words

        if j == len(hyp):
            return (0, len(ref) - i, 0)  # Delete remaining words

        if ref[i] == hyp[j]:
            return solve(i + 1, j + 1)

        s, d, ins = solve(i + 1, j + 1)
        substitute = (s + 1, d, ins)

        s, d, ins = solve(i + 1, j)
        delete = (s, d + 1, ins)

        s, d, ins = solve(i, j + 1)
        insert = (s, d, ins + 1)

        return min([substitute, delete, insert], key=sum)
    return solve(0, 0)

def wer(ref, hyp):
    ref = normalize_text(ref)
    hyp = normalize_text(hyp)
    s,d,i = edit_ops(ref.split(),hyp.split())
    N = len(ref.split())
    return np.round((s+d+i)/max(1,N),4)


def corpus_wer(refs, hyps):
    total_errors = 0
    total_words = 0

    for ref, hyp in zip(refs, hyps):
        ref_words = normalize_text(ref).split()
        hyp_words = normalize_text(hyp).split()

        s, d, i = edit_ops(ref_words, hyp_words)
        total_errors += s + d + i
        total_words += len(ref_words)

    return round(total_errors / max(1, total_words), 4)
