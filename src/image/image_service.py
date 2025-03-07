import cv2 as cv
import numpy as np
from keras.utils import img_to_array

from src.image.colors import WHITE_COLOR
from src.utils.array_util import array_to_np_array


class ImageService:

    def __init__(self):
        print("Init")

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
        return np.zeros((height, width), dtype=np.uint8)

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

    def draw_filled_contour(self, contour, image_to_draw_contour):
        cv.drawContours(image_to_draw_contour, [contour], -1, (255, 255, 255), thickness=cv.FILLED)

    def draw_filled_contour_by_color(self, contour, image_to_draw_contour, color):
        cv.drawContours(image_to_draw_contour, [contour], -1, color, thickness=cv.FILLED)

    def create_mini_image(self, grayscale_image, cent_x, cent_y):
        rows, cols = grayscale_image.shape
        new_width = int(cols / 3)
        new_height = int(rows / 2)

        from_x = int(cent_x - (new_width / 2))
        from_y = int(cent_y - (new_height / 2))

        return grayscale_image[from_y:from_y + new_height, from_x:from_x + new_width]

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