import numpy as np

def get_combined_images_using_threshold_averaging(mask_arrays, threshold=0.5):
    # Input - array contains arrays of tensorflow masks, float 32, normalize to [0-1]
    # Output - array of normal grayscale images
    res = []

    for masks in mask_arrays:
        avg = get_combined_image_using_threshold_averaging(masks, threshold)
        res.append(avg)

    return res

def get_combined_image_using_threshold_averaging(masks, threshold=0.5):
    # Input - tensorflow masks, float 32, normalize to [0-1]
    # Output - normal grayscale image

    avg_mask = np.mean(masks, axis=0)
    avg = (avg_mask > threshold).astype(np.uint8) * 255

    return np.squeeze(avg)
