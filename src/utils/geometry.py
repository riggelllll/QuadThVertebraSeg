import cv2 as cv
import numpy as np


class CenterOFObjectNotFound(Exception):
    pass


def get_center_of_object(grayscale_image):
    _, binary = cv.threshold(grayscale_image, 1, 255, cv.THRESH_BINARY)
    moments = cv.moments(binary)

    if moments["m00"] == 0:
        raise CenterOFObjectNotFound("Center of mass not found: object missing or image empty.")

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])

    return cx, cy

def calculate_distance(point1, point2):
    return np.linalg.norm(np.array(point1) - np.array(point2))

def approximate_points_vertical(_points, degree=2):
    _points = np.array(_points)
    x, y = _points[:, 0], _points[:, 1]

    coefficients = np.polyfit(y, x, degree)

    polynomial = np.poly1d(coefficients)

    y_fit = np.linspace(y.min(), y.max(), len(_points) * 2)
    x_fit = polynomial(y_fit)

    return np.column_stack([x_fit.astype(int), y_fit.astype(int)])

def vertical_extrapolation_down(_points, degree=3, new_y_values=None):
    _points = _points[_points[:, 1].argsort()]
    x, y = _points[:, 0], _points[:, 1]

    coeff = np.polyfit(y, x, degree)

    if new_y_values is None:
        new_y_values = np.linspace(y.max(), y.max() + 500, len(_points) * 2)

    new_x_values = np.polyval(coeff, new_y_values)

    new_x_values = np.round(new_x_values).astype(int)
    new_y_values = np.round(new_y_values).astype(int)

    return np.column_stack((new_x_values, new_y_values))

def vertical_extrapolation_top(_points, degree=3, new_y_values=None):
    _points = _points[_points[:, 1].argsort()]
    x, y = _points[:, 0], _points[:, 1]

    coeff = np.polyfit(y, x, degree)

    if new_y_values is None:
        new_y_values = np.linspace(y.min(), y.min() - 500, len(_points) * 2)

    new_x_values = np.polyval(coeff, new_y_values)

    new_x_values = np.round(new_x_values).astype(int)
    new_y_values = np.round(new_y_values).astype(int)

    return np.column_stack((new_x_values, new_y_values))

def closest_point(universe_point, point_list):
    try:
        if point_list.size == 0:
            return None
    except:
        if len(point_list) == 0:
            return None

    closest = point_list[0]
    min_distance = calculate_distance(universe_point, closest)

    for point in point_list[1:]:
        current_distance = calculate_distance(universe_point, point)
        if current_distance < min_distance:
            min_distance = current_distance
            closest = point

    return closest

def distance_bigger_other_distance_normal(distance1, distance2):
    return distance2 < distance1 < 1.19 * distance2

def distance_bigger_other_distance_abnormal(distance1, distance2):
    return distance1 > distance2 and 1.19 * distance2 < distance1

def distance_smaller_other_distance_normal(distance1, distance2):
    return distance1 < distance2 < 1.08 * distance1

def distance_smaller_other_distance_abnormal(distance1, distance2):
    return distance1 < distance2 and 1.08 * distance1 < distance2