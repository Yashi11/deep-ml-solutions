import numpy as np

def expected_calibration_error(y_true, y_prob, n_bins=10):
    """
    Calculate the Expected Calibration Error (ECE).
    
    Args:
        y_true: List or array of true binary labels (0 or 1)
        y_prob: List or array of predicted probabilities for the positive class
        n_bins: Number of bins for grouping predictions (default: 10)
    
    Returns:
        float: ECE value rounded to 3 decimal places
    """
    # Your code here
    if n_bins==0:
        raise ValueError

    y_prob = np.asarray(y_prob,dtype=float)
    y_true = np.asarray(y_true,dtype=int)

    n = len(y_prob)
    bin_size = 1/n_bins
    bins = []
    start = 0.0
    while start < 1:
        bin_ = []
        for i in range(len(y_prob)):
            if y_prob[i]>start and y_prob[i]<=(start+bin_size):
                bin_.append(i)
        bins.append(bin_)
        start += bin_size

    acc_bins = np.zeros(n_bins)
    conf_bins = np.zeros(n_bins)  
    samples_bins = np.zeros(n_bins)
    for j in range(n_bins):
        acc = 0.0
        conf = 0.0
        for i in bins[j]:
            if y_true[i]==1:
                acc += 1/len(bins[j])
            conf += y_prob[i]/len(bins[j])
        acc_bins[j] = acc
        conf_bins[j] = conf
        samples_bins[j] = len(bins[j])
    ece = np.sum((samples_bins/n)*np.abs(acc_bins-conf_bins))
    return np.round(ece,3)

     
