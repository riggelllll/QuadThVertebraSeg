from collections import namedtuple

__Color = namedtuple("Color", ["red", "green", "blue"])

BLACK_COLOR = __Color(0, 0, 0)
WHITE_COLOR = __Color(255, 255, 255)
GREEN_COLOR = __Color(0, 255, 0)
BLUE_COLOR = __Color(255, 0, 0)
RED_COLOR = __Color(0, 0, 255)
YELLOW_COLOR = __Color(0, 255, 255)
GREY_COLOR = __Color(155, 155, 155)