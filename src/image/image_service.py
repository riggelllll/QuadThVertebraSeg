import cv2 as cv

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

    def load_tf_image(self, path):

    def save_image(self, image, file_path):
        cv.imwrite(file_path, image)
    def say_hello(self):
        return "Hello"
