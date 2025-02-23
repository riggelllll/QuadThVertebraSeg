
class Ensemble:
    def __init__(self, number_of_models, paths_of_weights):
        self.number_of_models = number_of_models
        self.paths_of_weights = paths_of_weights
        self.models = []

    def create(self):
        print("ensemble was created")

    def add_models(self):
        for path in self.paths_of_weights:
            self.add_model()

    def add_model(self, model):
        self.models.append(model)

    def predict(self, image):

        #TODO return all predictions
        print("image was predicted")