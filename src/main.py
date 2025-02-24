# Press the green button in the gutter to run the script.
from src.ensembles.enseble import Ensemble
from src.ensembles.ensemble_methods import get_combined_images_using_threshold_averaging
from src.image.image_service import ImageService
from src.utils.file_paths import FilePaths

if __name__ == '__main__':
    print("Hello")

image_service = ImageService()

step_1_weights_file_paths = FilePaths()
step_1_weights_file_paths.add_files_from_directory("D:\\Python_Projects\\image-segmentation-keras\\full_research\\weights\\step_1")

step_1_test_images_file_paths = FilePaths()
step_1_test_images_file_paths.add_files_from_directory("D:\\Python_Projects\image-segmentation-keras\\article_new_network\dataset\\val_images")

step_1_ensemble = Ensemble(20, (512, 512, 1), 1, step_1_weights_file_paths.get_list_paths())
step_1_ensemble.create()

step_1_test_normalized_images = image_service.load_normalized_images_from_paths(step_1_test_images_file_paths.get_list_paths())

step_1_predictions = step_1_ensemble.predict_and_get(step_1_test_normalized_images)
step_1_avg = get_combined_images_using_threshold_averaging(step_1_predictions, 0.5)

for image in step_1_avg:
    image_service.show_image(image, "Image")
