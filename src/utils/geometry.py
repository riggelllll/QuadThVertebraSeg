import cv2 as cv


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