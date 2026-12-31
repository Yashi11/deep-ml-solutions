import numpy as np
def precision(y_true, y_pred):
    # Your code here
    # precision = true_positive/(true_positive + false_positive)
    true_positive = 0
    false_positive = 0
    for i in range(len(y_true)):
        if y_true[i]==1 and y_pred[i]==1:
            true_positive+=1
        elif y_true[i]==0 and y_pred[i]==1:
            false_positive+=1
    if true_positive+false_positive==0:
        return 0.0
    return true_positive/(true_positive+false_positive)