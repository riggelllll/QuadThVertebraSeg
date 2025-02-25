import cv2 as cv
import numpy as np
from keras.utils import img_to_array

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

        return normalized_images

    def create_empty_grayscale_image(self, width, height):
        return np.zeros((height, width), dtype=np.uint8)

    def save_image(self, image, file_path):
        cv.imwrite(file_path, image)

    def resize_image(self, image, image_shape):
        return cv.resize(image.copy(), image_shape)

    def show_image(self, image, window_name):
        cv.imshow(window_name, image)
        cv.waitKey(0)
        cv.destroyAllWindows()
