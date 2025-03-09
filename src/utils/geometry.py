import math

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

def get_perpendicular_line(point1, point2, from_point, length):
    direction = np.array([point2[0] - point1[0], point2[1] - point1[1]])
    perpendicular = np.array([-direction[1], direction[0]])
    perpendicular = perpendicular / np.linalg.norm(perpendicular)
    perpendicular *= length
    perp_point1 = np.array([from_point[0], from_point[1]]) + perpendicular
    perp_point2 = np.array([from_point[0], from_point[1]]) - perpendicular

    return perp_point1.astype(int), perp_point2.astype(int)

def get_box_sides_with_points(box):

    num_points_bottom = max(abs(box[3][0] - box[2][0]), abs(box[3][1] - box[2][1]))
    num_points_top = max(abs(box[0][0] - box[1][0]), abs(box[0][1] - box[1][1]))
    num_points = max(num_points_bottom, num_points_top)

    x_values_left = np.linspace(box[3][0], box[2][0], num_points, dtype=int)
    y_values_left = np.linspace(box[3][1], box[2][1], num_points, dtype=int)
    bottom_side_points = np.column_stack((x_values_left, y_values_left))

    x_values_right = np.linspace(box[0][0], box[1][0], num_points, dtype=int)
    y_values_right = np.linspace(box[0][1], box[1][1], num_points, dtype=int)
    top_side_points = np.column_stack((x_values_right, y_values_right))

    num_points_left= max(abs(box[0][0] - box[3][0]), abs(box[0][1] - box[3][1]))
    num_points_right = max(abs(box[1][0] - box[2][0]), abs(box[1][1] - box[2][1]))
    num_points = max(num_points_left, num_points_right)

    x_values_left = np.linspace(box[0][0], box[3][0], num_points, dtype=int)
    y_values_left = np.linspace(box[0][1], box[3][1], num_points, dtype=int)
    left_side_points = np.column_stack((x_values_left, y_values_left))

    x_values_right = np.linspace(box[1][0], box[2][0], num_points, dtype=int)
    y_values_right = np.linspace(box[1][1], box[2][1], num_points, dtype=int)
    right_side_points = np.column_stack((x_values_right, y_values_right))

    return top_side_points, right_side_points, bottom_side_points, left_side_points

def calculate_new_point(point, angle_degrees, distance):
    angle_radians = math.radians(angle_degrees)
    new_x = int(point[0] + distance * math.cos(angle_radians))
    new_y = int(point[1] + distance * math.sin(angle_radians))

    return [new_x, new_y]

def get_opposite_points(center, angle, distance):
    angle_rad = math.radians(angle)
    dx = distance * math.cos(angle_rad)
    dy = distance * math.sin(angle_rad)
    point1 = [int(center[0] + dx), int(center[1] + dy)]
    point2 = [int(center[0] - dx) , int(center[1] - dy)]

    return point1, point2

def angle_between_segments(p1, p2, p3):
    vector_a = np.array([p1[0] - p2[0], p1[1] - p2[1]])
    vector_b = np.array([p3[0] - p2[0], p3[1] - p2[1]])
    dot_product = np.dot(vector_a, vector_b)
    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)
    cos_angle = dot_product / (magnitude_a * magnitude_b)
    angle_rad = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    angle_deg = np.degrees(angle_rad)

    return angle_deg

def rotate_segment(point1, point2, angle_deg):
    angle_rad = np.radians(angle_deg)
    center_x = (point1[0] + point2[0]) / 2
    center_y = (point1[1] + point2[1]) / 2
    center = np.array([center_x, center_y])
    relative_point1 = np.array(point1) - center
    relative_point2 = np.array(point2) - center
    rotation_matrix = np.array([
        [np.cos(angle_rad), -np.sin(angle_rad)],
        [np.sin(angle_rad), np.cos(angle_rad)]
    ])
    rotated_point1 = np.dot(rotation_matrix, relative_point1) + center
    rotated_point2 = np.dot(rotation_matrix, relative_point2) + center
    rotated_point1 = [int(round(coord)) for coord in rotated_point1]
    rotated_point2 = [int(round(coord)) for coord in rotated_point2]

    return rotated_point1, rotated_point2

def parallel_segment(point1, point2, distance):
    p1 = np.array(point1, dtype=np.float32)
    p2 = np.array(point2, dtype=np.float32)
    vector = p2 - p1

    length = np.linalg.norm(vector)
    if length == 0:
        raise ValueError("The segment must not be of zero length.")

    normal = np.array([-vector[1], vector[0]]) / length
    offset = normal * distance
    new_point1 = p1 + offset
    new_point2 = p2 + offset

    return new_point1.astype(int).tolist(), new_point2.astype(int).tolist()

def calculate_polygon_area(points):
    n = points.shape[0]
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - y1 * x2
    return abs(area) / 2.0

def divide_contours_into_left_right(contour1, contour2):
    M1 = cv.moments(contour1)
    M2 = cv.moments(contour2)
    center1_x = int(M1['m10'] / M1['m00']) if M1['m00'] != 0 else 0
    center2_x = int(M2['m10'] / M2['m00']) if M2['m00'] != 0 else 0

    if center1_x < center2_x:
        left_contour = contour1
        right_contour = contour2
    else:
        left_contour = contour2
        right_contour = contour1

    return left_contour, right_contour