# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print("Hello")

from image.image_service import ImageService
from image.colors import *

image_service = ImageService()


print(image_service.say_hello())
