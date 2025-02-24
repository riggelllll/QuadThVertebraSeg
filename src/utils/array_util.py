import numpy as np


def array_to_np_array(array):
    return np.array(array)

def merge_arrays(array):
    merged = [[] for _ in range(len(array[0]))]

    for arr in array:
        for i, value in enumerate(arr):
            merged[i].append(value)

    return merged