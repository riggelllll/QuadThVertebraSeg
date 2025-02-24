import numpy as np

def get_combined_images_using_threshold_averaging(mask_arrays, threshold=128):
    # Input - array contains arrays of grayscale masks
    # Output - array of grayscale images
    res = []

    for masks in mask_arrays:
        avg = get_combined_image_using_threshold_averaging(masks, threshold)
        res.append(avg)

    return res

def get_combined_image_using_threshold_averaging(masks, threshold=128):
    # Input - grayscale masks
    # Output - grayscale image

    avg_mask = np.mean(masks, axis=0)
    avg = (avg_mask > threshold).astype(np.uint8) * 255

    return np.squeeze(avg)
