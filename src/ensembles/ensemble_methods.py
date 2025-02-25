import cv2 as cv
import numpy as np

from src.ensembles.averaging_threshold_types import AveragingThresholdTypes
from src.utils.image import get_largest_contour_from_contours, draw_filled_contour


def get_combined_images_using_threshold_averaging(mask_arrays, threshold: AveragingThresholdTypes):
    # Input - array contains arrays of grayscale masks
    # Output - array of grayscale images
    res = []

    for masks in mask_arrays:
        avg = get_combined_image_using_threshold_averaging(masks, threshold.value)
        res.append(avg)

    return res

def get_combined_image_using_threshold_averaging(masks, threshold: AveragingThresholdTypes):
    # Input - grayscale masks
    # Output - grayscale image

    avg_mask = np.mean(masks, axis=0)
    avg = (avg_mask > threshold.value).astype(np.uint8) * 255

    return np.squeeze(avg)

def get_refinement_mask(image, mask, kernel_size=3, iterations=2):
    result = None

    for iter in range(iterations):
        if iterations == 1:
            _label = mask.copy()
        else:
            if iter == 0:
                _label = mask.copy()
            else:
                _label = result.copy()

        ret, thresh = cv.threshold(_label, 127, 255, 0)
        contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        contour = get_largest_contour_from_contours(contours)

        contour_mask = np.zeros_like(_label)
        cv.drawContours(contour_mask, [contour], -1, (255, 255, 255), 1)
        new_contour = []

        half_kernel = kernel_size // 2

        for point in contour:
            x, y = point[0]

            x_min = max(0, x - half_kernel)
            x_max = min(_label.shape[1] - 1, x + half_kernel)
            y_min = max(0, y - half_kernel)
            y_max = min(_label.shape[0] - 1, y + half_kernel)

            found = False
            for i in range(x_min, x_max + 1):
                for j in range(y_min, y_max + 1):
                    if (i != x or j != y) and contour_mask[j, i] == 0:
                        if image[j, i] > image[y, x]:
                            new_contour.append([[i, j]])
                            found = True
                            break

                if found:
                    break
                else:
                    new_contour.append([[x, y]])
                    break

        new_contour = np.array(new_contour)
        res = np.zeros_like(_label)
        draw_filled_contour(new_contour, res)

        result = res.copy()

    return result