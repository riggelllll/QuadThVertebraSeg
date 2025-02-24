import numpy as np

from src.model.model import Model
from src.utils.array_util import array_to_np_array, merge_arrays


class Ensemble:
    def __init__(self, number_of_models, model_shape, num_of_classes, paths_of_weights):
        self.number_of_models = number_of_models
        self.paths_of_weights = paths_of_weights
        self.model_shape = model_shape
        self.num_of_classes = num_of_classes
        self.models = []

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
            predictions = model.predict_and_get(normalized_images)
            all_predictions.append(predictions)

        merged = merge_arrays(all_predictions)

        return merged