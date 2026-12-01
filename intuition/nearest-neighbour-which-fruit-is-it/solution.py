import numpy as np
def classify(point, known_points, labels):
    # point: a new fruit, [size, redness]
    # known_points: fruits you already know, one [size, redness] each
    # labels: their names, e.g. "apple"
    # return the label of the known fruit it's most like
    distance = ((np.array(known_points)-np.array(point))**2).sum(axis=1)
    nearest = np.argmin(distance)
    return labels[nearest]
