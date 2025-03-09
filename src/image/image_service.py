import cv2 as cv
import numpy as np
from keras.utils import img_to_array

from src.image.colors import WHITE_COLOR
from src.utils.array_util import array_to_np_array


class ImageService:

    def load_grayscale_image(self, path):
        return cv.imread(path, cv.IMREAD_GRAYSCALE)

    def load_rgb_image(self, path):
        bgr_image = cv.imread(path)
        return cv.cvtColor(bgr_image, cv.COLOR_BGR2RGB)

    def rgb_to_grayscale(self, rgb_image):
        return cv.cvtColor(rgb_image, cv.COLOR_RGB2GRAY)

    def grayscale_to_rgb(self, grayscale):
        return cv.cvtColor(grayscale, cv.COLOR_GRAY2RGB)

    def normalized_to_grayscale(self, normalized_image):
        binary_mask = (normalized_image > 0.5).astype(np.uint8)
        binary_mask *= 255

        return np.squeeze(binary_mask)

    def normalized_list_to_grayscale_list(self, normalized_list):
        res = []
        for normalized in normalized_list:
            grayscale = self.normalized_to_grayscale(normalized)
            res.append(grayscale)

        return res

    def grayscale_to_normalized(self, grayscale):
        img = img_to_array(grayscale) / 255.0

        return img

    def load_normalized_images_from_paths(self, images_paths) -> np.array:
        res = []
        for path in images_paths:
            grayscale = self.load_grayscale_image(path)
            normalized = self.grayscale_to_normalized(grayscale)

            res.append(normalized)

        return array_to_np_array(res)

    def resize_and_get_normalized_images_from_grayscale_images(self, grayscale_images, image_shape):
        normalized_images = []

        for grayscale in grayscale_images:
            resized = self.resize_image(grayscale, image_shape)
            normalized = self.grayscale_to_normalized(resized)
            normalized_images.append(normalized)

        return array_to_np_array(normalized_images)

    def create_empty_grayscale_image(self, width, height):
        return np.zeros((width, height), dtype=np.uint8)

    def create_empty_grayscale_image_by_image(self, image):
        return self.create_empty_grayscale_image(image.shape[0], image.shape[1])

    def save_image(self, image, file_path):
        cv.imwrite(file_path, image)

    def resize_image(self, image, image_shape):
        return cv.resize(image.copy(), image_shape)

    def show_image(self, image, window_name):
        cv.imshow(window_name, image)
        cv.waitKey(0)
        cv.destroyAllWindows()

    def get_largest_contour_from_contours(self, contours):
        if len(contours) > 0:
            largest_contour = max(contours, key=cv.contourArea)
            return largest_contour
        else:
            return None

    def get_largest_contour_by_image(self, grayscale_image):
        contours, hierarchy = cv.findContours(grayscale_image, cv.RETR_TREE, cv.CHAIN_APPROX_NONE)

        if len(contours) == 0:
            return None

        largest_contour = max(contours, key=cv.contourArea)

        return largest_contour

    def get_image_with_largest_contour(self, image):
        contour = self.get_largest_contour_by_image(image)
        res = self.create_empty_grayscale_image_by_image(image)
        if contour is None:
            return res
        else:
            self.draw_filled_contour(contour, res)
            return res

    def draw_contour_by_color(self, contour, image_to_draw_contour, color):
        cv.drawContours(image_to_draw_contour, [contour], 0, color, 1)

    def draw_filled_contour(self, contour, image_to_draw_contour):
        cv.drawContours(image_to_draw_contour, [contour], -1, (255, 255, 255), thickness=cv.FILLED)

    def draw_filled_contour_by_color(self, contour, image_to_draw_contour, color):
        cv.drawContours(image_to_draw_contour, [contour], -1, color, thickness=cv.FILLED)

    def create_mini_image_v1(self, grayscale_image, cent_x, cent_y):
        rows, cols = grayscale_image.shape
        new_width = int(cols / 3)
        new_height = int(rows / 2)

        from_x = int(cent_x - (new_width / 2))
        from_y = int(cent_y - (new_height / 2))

        return grayscale_image[from_y:from_y + new_height, from_x:from_x + new_width]

    def create_mini_image_v2(self, original_image, cent_x, cent_y, new_width, new_height):
        from_x = int(cent_x - (new_width / 2))
        from_y = int(cent_y - (new_height / 2))

        new_width = int(new_width)
        new_height = int(new_height)

        if from_x < 0:
            from_x = 0
        if from_y < 0:
            from_y = 0

        return original_image[from_y:from_y + new_height, from_x:from_x + new_width]

    def get_filled_th_sp_masks(self, masks, cut_images):
        res = []

        for masks_image, minis_image in zip(masks, cut_images):
            stencil = np.zeros(minis_image.shape).astype(minis_image.dtype)
            ret, thresh = cv.threshold(masks_image, 127, 255, 0)
            contours, hierarchy = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            color = WHITE_COLOR
            cv.fillPoly(stencil, contours, color)
            res.append(cv.bitwise_and(minis_image, stencil))

        return res

    def delete_artefact_vertically(self, image):
        contour = self.get_largest_contour_by_image(image)

        rect = cv.minAreaRect(contour)
        box = cv.boxPoints(rect)
        box = np.int0(box)

        start_idx = np.argmin(np.sum(box, axis=1))
        box = np.roll(box, -start_idx, axis=0)

        num_points_bottom = max(abs(box[3][0] - box[2][0]), abs(box[3][1] - box[2][1]))
        num_points_top = max(abs(box[0][0] - box[1][0]), abs(box[0][1] - box[1][1]))
        num_points = max(num_points_bottom, num_points_top)

        x_values_left = np.linspace(box[3][0], box[2][0], num_points, dtype=int)
        y_values_left = np.linspace(box[3][1], box[2][1], num_points, dtype=int)
        bottom_side_points = np.column_stack((x_values_left, y_values_left))

        x_values_right = np.linspace(box[0][0], box[1][0], num_points, dtype=int)
        y_values_right = np.linspace(box[0][1], box[1][1], num_points, dtype=int)
        top_side_points = np.column_stack((x_values_right, y_values_right))

        bottom_side_points = bottom_side_points[1:-1]
        top_side_points = top_side_points[1:-1]

        num_pixels = []

        for i in range(len(bottom_side_points)):
            num = self.get_number_white_pixels_between_points(top_side_points[i], bottom_side_points[i], image)
            num_pixels.append(num)

        average = sum(num_pixels) / len(num_pixels)

        for i in range(len(num_pixels)):
            num = self.get_number_white_pixels_between_points(top_side_points[i], bottom_side_points[i], image)

            if num < average * 0.5:
                cv.line(image, top_side_points[i], bottom_side_points[i], (0, 0, 0), 1)

        contour = self.get_largest_contour_by_image(image)
        after = self.create_empty_grayscale_image_by_image(image)
        self.draw_filled_contour(contour, after)

        kernel = cv.getStructuringElement(cv.MORPH_RECT, (10, 10))
        after = cv.dilate(after, kernel, iterations=2)

        return after

    def delete_artefact_horizontally(self, image):
        contour = self.get_largest_contour_by_image(image)

        rect = cv.minAreaRect(contour)
        box = cv.boxPoints(rect)
        box = np.int0(box)

        start_idx = np.argmin(np.sum(box, axis=1))
        box = np.roll(box, -start_idx, axis=0)

        num_points_left = max(abs(box[0][0] - box[3][0]), abs(box[0][1] - box[3][1]))
        num_points_right = max(abs(box[1][0] - box[2][0]), abs(box[1][1] - box[2][1]))
        num_points = max(num_points_left, num_points_right)

        x_values_left = np.linspace(box[0][0], box[3][0], num_points, dtype=int)
        y_values_left = np.linspace(box[0][1], box[3][1], num_points, dtype=int)
        left_side_points = np.column_stack((x_values_left, y_values_left))

        x_values_right = np.linspace(box[1][0], box[2][0], num_points, dtype=int)
        y_values_right = np.linspace(box[1][1], box[2][1], num_points, dtype=int)
        right_side_points = np.column_stack((x_values_right, y_values_right))

        left_side_points = left_side_points[1:-1]
        right_side_points = right_side_points[1:-1]

        num_pixels = []

        for i in range(len(left_side_points)):
            num = self.get_number_white_pixels_between_points(right_side_points[i], left_side_points[i], image)
            num_pixels.append(num)

        average = sum(num_pixels) / len(num_pixels)

        for i in range(len(num_pixels)):
            num = self.get_number_white_pixels_between_points(right_side_points[i], left_side_points[i], image)

            if num < average * 0.5:
                cv.line(image, right_side_points[i], left_side_points[i], (0, 0, 0), 1)

        contour = self.get_largest_contour_by_image(image)
        after = self.create_empty_grayscale_image_by_image(image)
        self.draw_filled_contour(contour, after)

        kernel = cv.getStructuringElement(cv.MORPH_RECT, (10, 10))
        after = cv.dilate(after, kernel, iterations=2)

        return after

    def get_number_white_pixels_between_points(self, point1, point2, image):
        count = 0
        x_values, y_values = self.get_points_between_2_points(point1, point2)

        for x, y in zip(x_values, y_values):
            if x < image.shape[0] and y < image.shape[0]:
                if image[y, x] == 255:
                    count += 1

        return count

    def get_points_between_2_points(self, point1, point2):
        num = max(abs(point1[0] - point2[0]), abs(point1[1] - point2[1]))
        x_values = np.linspace(point1[0], point2[0], num, dtype=int)
        y_values = np.linspace(point1[1], point2[1], num, dtype=int)
        # points = np.column_stack((x_values, y_values))

        return x_values, y_values

    def get_number_of_white_pixels_in_box(self, box, grayscale):
        x_min, y_min = np.min(box, axis=0)
        x_max, y_max = np.max(box, axis=0)

        white_pixel_count = 0
        for y in range(y_min, y_max + 1):
            for x in range(x_min, x_max + 1):
                if y >= 511:
                    y = 511
                if x >= 511:
                    x = 511

                if cv.pointPolygonTest(box, (x, y), False) >= 0:
                    if grayscale[y, x] == 255:
                        white_pixel_count += 1

        return white_pixel_count

    def get_intersection_points_between_left_right_sides_and_contour(self, left_point, right_point, image, contour_color):
        num_points = max(abs(right_point[0] - left_point[0]), abs(right_point[1] - left_point[1]))
        x_values = np.linspace(left_point[0], right_point[0], num_points, dtype=int)
        y_values = np.linspace(left_point[1], right_point[1], num_points, dtype=int)

        intersection_points = []

        for x, y in zip(x_values, y_values):
            if x < image.shape[0] and y < image.shape[0]:
                if image[y, x] == contour_color:
                    intersection_points.append([x, y])

        if len(intersection_points) == 0 or len(intersection_points) == 1:
            return None, None
        else:
            return intersection_points[0], intersection_points[-1]

    def get_intersection_point_between_left_right_sides_and_contour(self, left_point, right_point, image, contour_color):
        num_points = max(abs(right_point[0] - left_point[0]), abs(right_point[1] - left_point[1]))
        x_values = np.linspace(left_point[0], right_point[0], num_points, dtype=int)
        y_values = np.linspace(left_point[1], right_point[1], num_points, dtype=int)

        intersection_points = []

        for x, y in zip(x_values, y_values):
            if (image.shape[1] > x >= 0) and (image.shape[0] > y >= 0):
                if image[y, x] == contour_color:
                    intersection_points.append([x, y])

        if len(intersection_points) == 0:
            return None
        else:
            return intersection_points[-1]