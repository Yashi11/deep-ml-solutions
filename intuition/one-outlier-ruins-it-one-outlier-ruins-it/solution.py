import numpy as np
def quantize(weights, group_size):
    # weights: the numbers to store
    # group_size: how many neighbouring weights share one scale
    # a weight is stored as round(weight / scale), a whole number from -127 to 127
    # return the weights rebuilt from storage (stored number * scale)
    result = []
    for i in range(0,len(weights), group_size):
        group = weights[i:i+group_size]
        largest = max(abs(w) for w in group)

        if largest==0:
            result.extend([0.0]*group_size)
            continue
        scale = largest/127
        result.extend(round(w/scale)*scale for w in group)
    return result

