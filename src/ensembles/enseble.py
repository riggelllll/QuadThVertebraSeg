import gc
from keras import backend as K
import numpy as np

from src.image.image_service import ImageService
from src.model.model import Model
from src.utils.array_util import merge_arrays


class Ensemble:
    def __init__(self, number_of_models, model_shape, num_of_classes, paths_of_weights):
        self.number_of_models = number_of_models
        self.paths_of_weights = paths_of_weights
        self.model_shape = model_shape
        self.num_of_classes = num_of_classes
        self.models = []
        self.image_service = ImageService()

    def create(self):
        for i in range(self.number_of_models):
            model = self.init_model(self.paths_of_weights[i])
            self.add_model(model)

    def init_model(self, path):
        model = Model(self.model_shape, self.num_of_classes)
        model.create_model()
        model.add_weights(path)

        return model

    def add_model(self, model):
        self.models.append(model)

    def predict_and_get(self, normalized_images: np.array):
        all_predictions = []

        for model in self.models:
            normalized_predictions = model.predict_and_get(normalized_images)
            grayscale_predictions = self.image_service.normalized_list_to_grayscale_list(normalized_predictions)
            all_predictions.append(grayscale_predictions)

        merged = merge_arrays(all_predictions)

        K.clear_session()
        gc.collect()

        return merged