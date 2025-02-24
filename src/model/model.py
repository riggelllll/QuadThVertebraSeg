import numpy as np
from keras.layers import Input, Conv2D, BatchNormalization, Activation, MaxPooling2D, Conv2DTranspose, \
    concatenate
from tensorflow import keras


class Model:
    def __init__(self, input_shape, num_classes):
        self.__model = None
        self.__input_shape = input_shape
        self.__num_classes = num_classes

    def create_model(self):
        self.__create_dilated_unet(self.__input_shape, self.__num_classes)

    def __create_dilated_unet(self, input_shape, num_classes=1):
        inputs = Input(shape=input_shape)

        conv1 = self.__dilated_conv_block(inputs, 64, dilation_rate=1)
        pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)

        conv2 = self.__dilated_conv_block(pool1, 128, dilation_rate=2)
        pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)

        conv3 = self.__dilated_conv_block(pool2, 256, dilation_rate=4)
        pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)

        conv4 = self.__dilated_conv_block(pool3, 512, dilation_rate=8)
        pool4 = MaxPooling2D(pool_size=(2, 2))(conv4)

        bottleneck = self.__dilated_conv_block(pool4, 1024, dilation_rate=16)

        upconv4 = Conv2DTranspose(512, (2, 2), strides=(2, 2), padding='same')(bottleneck)
        upconv4 = concatenate([upconv4, conv4])
        dec4 = self.__dilated_conv_block(upconv4, 512, dilation_rate=8)

        upconv3 = Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(dec4)
        upconv3 = concatenate([upconv3, conv3])
        dec3 = self.__dilated_conv_block(upconv3, 256, dilation_rate=4)

        upconv2 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(dec3)
        upconv2 = concatenate([upconv2, conv2])
        dec2 = self.__dilated_conv_block(upconv2, 128, dilation_rate=2)

        upconv1 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(dec2)
        upconv1 = concatenate([upconv1, conv1])
        dec1 = self.__dilated_conv_block(upconv1, 64, dilation_rate=1)

        outputs = Conv2D(num_classes, (1, 1), activation='sigmoid')(dec1)

        model = keras.models.Model(inputs=[inputs], outputs=[outputs])
        self.__model = model

    def __dilated_conv_block(self, input_tensor, filters, dilation_rate):
        x = Conv2D(filters, (3, 3), padding='same', dilation_rate=dilation_rate)(input_tensor)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        x = Conv2D(filters, (3, 3), padding='same', dilation_rate=dilation_rate)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        return x

    def get_model(self):
        return self.__model

    def get_input_size(self):
        return self.__model.input_shape[1:3]

    def add_weights(self, path):
        self.__model.load_weights(path)

    def predict_and_get(self, normalized_images: np.array):
        return self.__model.predict(normalized_images, batch_size=2)