import numpy as np

def calculate_contrast(img) -> int:
    """
    Calculate the contrast of a grayscale image.
    Args:
        img (numpy.ndarray): 2D array representing a grayscale image with pixel values between 0 and 255.
    """
    # Your code here
    img = np.asarray(img,dtype=int)
    max_scale = np.max(img)
    min_scale = np.min(img)
    return max_scale-min_scale