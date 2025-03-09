import math

import numpy as np


def array_to_np_array(array):
    return np.array(array)

def merge_arrays(array):
    merged = [[] for _ in range(len(array[0]))]

    for arr in array:
        for i, value in enumerate(arr):
            merged[i].append(value)

    return merged

def split_into_2_arrays(arr):
    div_coeff = 1.0
    mid_index = int((len(arr) - 1) / 2)
    required_amount = int((math.ceil(len(arr) * div_coeff)) / 2)

    min_index = (mid_index + 1) - required_amount
    max_index = mid_index + required_amount

    arr_left = arr[min_index: mid_index + 1]
    arr_right = arr[mid_index + 1: max_index + 1]

    return np.array(arr_left), np.array(arr_right)

def array_to_string(arr):
    return '\t'.join(map(str, arr))
