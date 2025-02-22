import cv2 as cv

class ImageService:

    def __init__(self):
        print("Init")
    def load_image(self, path):

        return cv.imread(path)

    def load_tf_image(self, path):

    def save_image(self, image, file_path):
        cv.imwrite(file_path, image)
    def say_hello(self):
        return "Hello"
