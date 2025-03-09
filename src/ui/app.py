import gc
import os
import tkinter as tk
from tkinter import Menu, filedialog

from PIL import Image, ImageTk
from keras import backend as K
import cv2 as cv
import numpy as np

from src.ensembles.averaging_threshold_types import AveragingThresholdTypes
from src.ensembles.ensemble import Ensemble
from src.ensembles.ensemble_methods import get_refinement_mask, get_combined_image_using_threshold_averaging, \
    get_combined_image_using_union, get_combined_image_using_shape_averaging
from src.image.colors import WHITE_COLOR, BLUE_COLOR, RED_COLOR, GREY_COLOR, GREEN_COLOR
from src.image.image_service import ImageService
from src.ui.averaging_types import AveragingTypes
from src.utils.array_util import split_into_2_arrays, array_to_string
from src.utils.file_paths import FilePaths
from src.utils.geometry import get_center_of_object, calculate_distance, approximate_points_vertical, \
    vertical_extrapolation_down, vertical_extrapolation_top, closest_point, distance_bigger_other_distance_abnormal, \
    distance_bigger_other_distance_normal, distance_smaller_other_distance_abnormal, \
    distance_smaller_other_distance_normal, angle_between_segments, rotate_segment, calculate_new_point, \
    get_perpendicular_line
from src.utils.io import append_to_file


class App:

    STEP_1 = 1
    STEP_2 = 2
    STEP_3 = 3
    STEP_4 = 4
    STEP_5 = 5
    STEP_6 = 6
    STEP_7 = 7
    STEP_8 = 8
    STEP_9 = 9
    STEP_10 = 10
    STEP_11 = 11

    WEIGHTS_STEP_1 = "../weights/step_1"
    WEIGHTS_STEP_2 = "../weights/step_2"
    WEIGHTS_STEP_3 = "../weights/step_3"
    WEIGHTS_STEP_4 = "../weights/step_4"
    WEIGHTS_STEP_5 = "../weights/step_5"
    WEIGHTS_STEP_6 = "../weights/step_6"
    WEIGHTS_STEP_7 = "../weights/step_7"

    OUTPUT_ROOT_FOLDER = "../output/"
    OUTPUT_STEP_1_AVG_FOLDER = "step_1_avg/"
    OUTPUT_STEP_1_CUT_FOLDER = "step_1_cut/"
    OUTPUT_STEP_2_AVG_FOLDER = "step_2_avg/"
    OUTPUT_STEP_2_CUT_FOLDER = "step_2_cut/"
    OUTPUT_STEP_3_AVG_FOLDER = "step_3_avg/"
    OUTPUT_STEP_4_AVG_FOLDER = "step_4_avg/"
    OUTPUT_STEP_5_AVG_FOLDER = "step_5_avg/"
    OUTPUT_STEP_6_AVG_FOLDER = "step_6_avg/"
    OUTPUT_STEP_7_AVG_FOLDER = "step_7_avg/"
    OUTPUT_STEP_8_AVG_FOLDER = "step_8_avg/"
    OUTPUT_STEP_9_AVG_FOLDER = "step_9_avg/"
    OUTPUT_STEP_10_AVG_FOLDER = "step_10_avg/"
    OUTPUT_STEP_7_CUT_FOLDER = "step_7_cut/"
    OUTPUT_STEP_8_CUT_FOLDER = "step_8_cut/"
    OUTPUT_STEP_9_CUT_FOLDER = "step_9_cut/"
    OUTPUT_STEP_10_CUT_FOLDER = "step_10_cut/"

    OUTPUT_STEP_7_DIAGNOSTIC_FOLDER = "step_7_diagnostic/"
    OUTPUT_STEP_8_DIAGNOSTIC_FOLDER = "step_8_diagnostic/"
    OUTPUT_STEP_9_DIAGNOSTIC_FOLDER = "step_9_diagnostic/"
    OUTPUT_STEP_10_DIAGNOSTIC_FOLDER = "step_10_diagnostic/"

    OUTPUT_DIAGNOSTIC_FILE = "diagnostic_data.txt"

    INPUT_SHAPE = (512, 512, 1)
    NUM_OF_CLASSES = 1

    NUM_MODELS_IN_ENSEMBLE = 10


    INDEX_DISTANCE_COEFFICIENT = 2.5



    def __init__(self, window_width, window_height) -> None:
        self.window_width = window_width
        self.window_height = window_height

        self.image_service = ImageService()

        self.micro_th_coefficients = [1.9, 1.7]

        self.averaging_modes_for_steps = {
            self.STEP_1: AveragingTypes.AVERAGING_THRESHOLD_1_2,
            self.STEP_2: AveragingTypes.AVERAGING_THRESHOLD_1_2,
            self.STEP_3: AveragingTypes.AVERAGING_THRESHOLD_1_2,
            self.STEP_4: AveragingTypes.AVERAGING_THRESHOLD_1_2,
            self.STEP_5: AveragingTypes.AVERAGING_THRESHOLD_1_2,
            self.STEP_6: AveragingTypes.AVERAGING_THRESHOLD_1_2,
            self.STEP_7: AveragingTypes.AVERAGING_THRESHOLD_1_2
        }

        self.refinement_using_for_steps = {
            self.STEP_1: False,
            self.STEP_2: False,
            self.STEP_3: False,
            self.STEP_4: False,
            self.STEP_5: False,
            self.STEP_6: False,
            self.STEP_7: False
        }

        self.step_1_grayscale_predictions = None
        self.step_2_grayscale_predictions = None
        self.step_3_grayscale_predictions = None
        self.step_4_grayscale_predictions = None
        self.step_5_grayscale_predictions = None
        self.step_6_grayscale_predictions = None
        self.step_7_grayscale_predictions = None
        self.step_8_grayscale_predictions = None
        self.step_9_grayscale_predictions = None
        self.step_10_grayscale_predictions = None
        self.step_1_avg = []
        self.step_1_cut = []
        self.step_2_avg = []
        self.step_2_cut = []
        self.step_3_avg = []
        self.step_4_avg = []
        self.step_5_avg = []
        self.step_6_avg = []
        self.step_7_avg = []
        self.step_8_avg = []
        self.step_9_avg = []
        self.step_10_avg = []

        self.step_7_cut = []
        self.step_8_cut = []
        self.step_9_cut = []
        self.step_10_cut = []

        self.step_7_diagnostic = []
        self.step_8_diagnostic = []
        self.step_9_diagnostic = []
        self.step_10_diagnostic = []

        self.diagnostic_data = []

        self.middle_lines = []
        self.th_8_centers = None
        self.th_9_centers = None
        self.th_10_centers = None
        self.th_11_centers = None

        self.step_1_cut_centers = []
        self.step_2_cut_middle_lines = []

        self.active_image_name_index = 0

        self.input_files = FilePaths()
        self.input_images = []
        self.input_images_size = 0

        self.step_1_weights_file_paths = FilePaths()
        self.step_2_weights_file_paths = FilePaths()
        self.step_3_weights_file_paths = FilePaths()
        self.step_4_weights_file_paths = FilePaths()
        self.step_5_weights_file_paths = FilePaths()
        self.step_6_weights_file_paths = FilePaths()
        self.step_7_weights_file_paths = FilePaths()

        self.step_1_ensemble = None
        self.step_2_ensemble = None
        self.step_3_ensemble = None
        self.step_4_ensemble = None
        self.step_5_ensemble = None
        self.step_6_ensemble = None
        self.step_7_ensemble = None


        ###TKINTER UI Elements
        self.root = tk.Tk()
        self.menu_bar = Menu(self.root)
        self.file_menu = Menu(self.menu_bar, tearoff=0)
        self.averaging_menu = Menu(self.menu_bar, tearoff=0)
        self.reference_menu = Menu(self.menu_bar, tearoff=0)
        self.listbox_for_images_names = tk.Listbox(self.root, width=30, height=20)
        self.image_view = tk.Label(self.root, width=512, height=512)
        self.execute_button = tk.Button(self.root, text="Execute", command=self.__on_execute_button_click_command)
        self.tabs_frame = tk.Frame(self.root)
        self.tab0_button = tk.Button(self.tabs_frame, text="Step 0", command=lambda: (self.__set_active_tab(self.tab0_button), self.__show_image(self.input_images[self.active_image_name_index])))
        self.tab1_button = tk.Button(self.tabs_frame, text="Step 1", command=lambda: (self.__set_active_tab(self.tab1_button), self.__show_image(self.step_1_avg[self.active_image_name_index])))
        self.tab1_5_button = tk.Button(self.tabs_frame, text="Step 1.5", command=lambda: (self.__set_active_tab(self.tab1_5_button), self.__show_image(self.step_1_cut[self.active_image_name_index])))
        self.tab2_button = tk.Button(self.tabs_frame, text="Step 2", command=lambda: (self.__set_active_tab(self.tab2_button), self.__show_image(self.step_2_avg[self.active_image_name_index])))
        self.tab2_5_button = tk.Button(self.tabs_frame, text="Step 2.5", command=lambda: (self.__set_active_tab(self.tab2_5_button), self.__show_image(self.step_2_cut[self.active_image_name_index])))
        self.tab3_button = tk.Button(self.tabs_frame, text="Step 3", command=lambda: (self.__set_active_tab(self.tab3_button), self.__show_image(self.step_3_avg[self.active_image_name_index])))
        self.tab4_button = tk.Button(self.tabs_frame, text="Step 4", command=lambda: (self.__set_active_tab(self.tab4_button), self.__show_image(self.step_4_avg[self.active_image_name_index])))
        self.tab5_button = tk.Button(self.tabs_frame, text="Step 5", command=lambda: (self.__set_active_tab(self.tab5_button), self.__show_image(self.step_5_avg[self.active_image_name_index])))
        self.tab6_button = tk.Button(self.tabs_frame, text="Step 6", command=lambda: (self.__set_active_tab(self.tab6_button), self.__show_image(self.step_6_avg[self.active_image_name_index])))
        self.tab7_button = tk.Button(self.tabs_frame, text="Step 7", command=lambda: (self.__set_active_tab(self.tab7_button), self.__show_image(self.step_7_avg[self.active_image_name_index])))
        self.tab8_button = tk.Button(self.tabs_frame, text="Step 8", command=lambda: (self.__set_active_tab(self.tab8_button), self.__show_image(self.step_8_avg[self.active_image_name_index])))
        self.tab9_button = tk.Button(self.tabs_frame, text="Step 9", command=lambda: (self.__set_active_tab(self.tab9_button), self.__show_image(self.step_9_avg[self.active_image_name_index])))
        self.tab10_button = tk.Button(self.tabs_frame, text="Step 10", command=lambda: (self.__set_active_tab(self.tab10_button), self.__show_image(self.step_10_avg[self.active_image_name_index])))
        self.active_button = self.tab0_button

    def run(self):
        self.__init_weights_paths()
        self.__create_ui()

    def __create_ui(self):
        self.__create_main_window()
        self.__create_menus()
        self.__create_listbox_for_images_names()
        self.__create_image_view()
        self.__create_execute_button()
        self.__create_tabs()

        self.root.mainloop()


    def __create_main_window(self):
        self.root.title("QuadVertebraSeg")
        self.root.geometry(f"{self.window_width}x{self.window_height}")

    def __create_menus(self):
        self.__create_file_menu()
        self.__create_averaging_menu()
        self.__create_reference_menu()

        self.root.config(menu=self.menu_bar)

    def __create_file_menu(self):
        self.file_menu.add_command(label="Open", command=self.__open_images_command)
        self.file_menu.add_command(label="Reset", command=self.__reset_command)
        self.file_menu.add_command(label="Exit", command=self.__close_app_command)
        self.menu_bar.add_cascade(label="File", menu=self.file_menu)

    def __create_averaging_menu(self):
        self.averaging_menu.add_command(label="Choose methods", command=self.__show_averaging_modal)
        self.menu_bar.add_cascade(label="Averaging", menu=self.averaging_menu)

    def __create_reference_menu(self):
        self.reference_menu.add_command(label="Info", command=self.__info_command)
        self.menu_bar.add_cascade(label="Reference", menu=self.reference_menu)

    def __create_listbox_for_images_names(self):
        self.listbox_for_images_names.place(x=0, y=0)
        self.listbox_for_images_names.bind("<<ListboxSelect>>", self.__on_image_name_select)

    def __create_image_view(self):
        self.image_view.place(relx=0.5, rely=0.5, anchor="center")

    def __create_execute_button(self):
        self.execute_button.place(relx=0.5, rely=1.0, y=-50, anchor="s")

    def __create_tabs(self):
        self.tabs_frame.pack(side="top", pady=10)

        self.__style_button(self.tab0_button, active=True)
        self.tab0_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab1_button)
        self.tab1_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab1_5_button)
        self.tab1_5_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab2_button)
        self.tab2_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab2_5_button)
        self.tab2_5_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab3_button)
        self.tab3_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab4_button)
        self.tab4_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab5_button)
        self.tab5_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab6_button)
        self.tab6_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab7_button)
        self.tab7_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab8_button)
        self.tab8_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab9_button)
        self.tab9_button.pack(side="left", padx=5, pady=5)

        self.__style_button(self.tab10_button)
        self.tab10_button.pack(side="left", padx=5, pady=5)

    def __open_images_command(self):
        self.__reset_all_data_and_load_images_via_loader()

    def __reset_all_data_and_load_images_via_loader(self):
        self.__delete_files_in_subdirectories()
        self.__load_images_via_explorer()
        self.__init_all_arrays()

    def __load_images_via_explorer(self):
        filetypes = (("Images", "*.png *.jpg *.jpeg *.bmp *.gif"), ("All files", "*.*"))
        input_files_paths = filedialog.askopenfilenames(title="Choose images", filetypes=filetypes)
        self.input_files.add_files_from_paths(input_files_paths)
        self.__update_input_images_size()
        self.__update_image_list()
        self.__load_images_as_opencv()

    def __load_images_as_opencv(self):
        for path in self.input_files.get_list_paths():
            grayscale = self.image_service.load_grayscale_image(path)
            self.input_images.append(grayscale)

    def __init_all_arrays(self):
        self.step_1_grayscale_predictions = [[] for _ in range(self.input_images_size)]
        self.step_2_grayscale_predictions = [[] for _ in range(self.input_images_size)]
        self.step_3_grayscale_predictions = [[] for _ in range(self.input_images_size)]
        self.step_4_grayscale_predictions = [[] for _ in range(self.input_images_size)]
        self.step_5_grayscale_predictions = [[] for _ in range(self.input_images_size)]
        self.step_6_grayscale_predictions = [[] for _ in range(self.input_images_size)]
        self.step_7_grayscale_predictions = [[] for _ in range(self.input_images_size)]
        self.step_8_grayscale_predictions = [[] for _ in range(self.input_images_size)]
        self.step_9_grayscale_predictions = [[] for _ in range(self.input_images_size)]
        self.step_10_grayscale_predictions = [[] for _ in range(self.input_images_size)]

        self.th_8_centers = [[] for _ in range(self.input_images_size)]
        self.th_9_centers = [[] for _ in range(self.input_images_size)]
        self.th_10_centers = [[] for _ in range(self.input_images_size)]
        self.th_11_centers = [[] for _ in range(self.input_images_size)]

        self.step_7_cut = [[] for _ in range(self.input_images_size)]
        self.step_8_cut = [[] for _ in range(self.input_images_size)]
        self.step_9_cut = [[] for _ in range(self.input_images_size)]
        self.step_10_cut = [[] for _ in range(self.input_images_size)]

    def __delete_files_in_subdirectories(self):
        for root, dirs, files in os.walk(self.OUTPUT_ROOT_FOLDER):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    os.remove(file_path)
                except Exception as e:
                    print(f"Cannot delete {file_path}: {e}")

    def __update_input_images_size(self):
        self.input_images_size = self.input_files.get_size()

    def __update_image_list(self):
        self.__clear_listbox()
        self.__add_names_to_listbox()

    def __clear_listbox(self):
        self.listbox_for_images_names.delete(0, tk.END)

    def __add_names_to_listbox(self):
        for file_name in self.input_files.get_list_names():
            self.listbox_for_images_names.insert(tk.END, file_name)

    def __set_active_tab(self, button):
        self.__style_button(self.active_button)
        self.__style_button(button, active=True)
        self.active_button = button

    def __style_button(self, button, active=False):
        if active:
            button.config(
                relief="sunken",
                bg="#d9d9d9",
                fg="black",
            )
        else:
            button.config(
                relief="raised",
                bg="#f0f0f0",
                fg="black",
            )

    def __on_image_name_select(self):
        selected_index = self.listbox_for_images_names.curselection()
        if selected_index:
            index = selected_index[0]
            self.active_image_name_index = index
            if self.active_button == self.tab0_button:
                self.__show_image(self.input_images[index])
            elif self.active_button == self.tab1_button:
                self.__show_image(self.step_1_avg[index])
            elif self.active_button == self.tab1_5_button:
                self.__show_image(self.step_1_cut[index])
            elif self.active_button == self.tab2_button:
                self.__show_image(self.step_2_avg[index])
            elif self.active_button == self.tab2_5_button:
                self.__show_image(self.step_2_cut[index])
            elif self.active_button == self.tab3_button:
                self.__show_image(self.step_3_avg[index])
            elif self.active_button == self.tab4_button:
                self.__show_image(self.step_4_avg[index])
            elif self.active_button == self.tab5_button:
                self.__show_image(self.step_5_avg[index])
            elif self.active_button == self.tab6_button:
                self.__show_image(self.step_6_avg[index])
            elif self.active_button == self.tab7_button:
                self.__show_image(self.step_7_avg[index])
            elif self.active_button == self.tab8_button:
                self.__show_image(self.step_8_avg[index])
            elif self.active_button == self.tab9_button:
                self.__show_image(self.step_9_avg[index])
            elif self.active_button == self.tab10_button:
                self.__show_image(self.step_10_avg[index])

    def __show_image(self, cv_image):
        resized = self.image_service.resize_image(cv_image.copy(), self.INPUT_SHAPE[:2])
        img_pil = Image.fromarray(resized)
        img_tk = ImageTk.PhotoImage(img_pil)
        self.image_view.config(image=img_tk)
        self.image_view.image = img_tk

    def __info_command(self):
        self.__open_modal("Step 1 avg - Averaging mask of input image\n"
                   "Step 1 cut - Cut out area of input image\n"
                   "Step 2 avg - Averaging mask of cut out area\n"
                   "Step 2 cut - Cut out area only of 4 vertebrae of step 2 avg and step 1 cut\n"
                   "Step 3 avg - Averaging mask of TH8\n"
                   "Step 4 avg - Averaging mask of TH9\n"
                   "Step 5 avg - Averaging mask of TH10\n"
                   "Step 6 avg - Averaging mask of TH11\n"
                   "Step 7 cut - Cut out TH8 micro of step 1 cut\n"
                   "Step 7 avg - Averaging mask of TH8 of step 7 cut\n"
                   "Step 8 cut - Cut out TH9 micro of step 1 cut\n"
                   "Step 8 avg - Averaging mask of TH9 of step 8 cut\n"
                   "Step 9 cut - Cut out TH10 micro of step 1 cut\n"
                   "Step 9 avg - Averaging mask of TH10 of step 9 cut\n"
                   "Step 10 cut - Cut out TH10 micro of step 1 cut\n"
                   "Step 10 avg - Averaging mask of TH11 of step 10 cut")

    def __open_modal(self, text):
        modal_window = tk.Toplevel(self.root)
        modal_window.title("Modal window")
        modal_window.geometry("400x300")

        modal_window.grab_set()

        label = tk.Label(modal_window, text=text)
        label.pack(pady=20)

        close_button = tk.Button(modal_window, text="Close", command=modal_window.destroy)
        close_button.pack(pady=10)

    def __show_averaging_modal(self):
        self.micro_th_coefficients = []

        modal = tk.Toplevel(self.root)
        modal.title("Averaging methods")
        modal.geometry("1200x600")

        def update_mode(block_num, var):
            selected_option = var.get()
            if selected_option == "Averaging 1/2":
                self.averaging_modes_for_steps[block_num] = AveragingTypes.AVERAGING_THRESHOLD_1_2
            elif selected_option == "Averaging 2/3":
                self.averaging_modes_for_steps[block_num] = AveragingTypes.AVERAGING_THRESHOLD_2_3
            elif selected_option == "Averaging shape":
                self.averaging_modes_for_steps[block_num] = AveragingTypes.AVERAGING_SHAPE
            elif selected_option == "Averaging union":
                self.averaging_modes_for_steps[block_num] = AveragingTypes.AVERAGING_UNION

        def update_checkbox(block_num, var):
            self.refinement_using_for_steps[block_num] = var.get()

        for i in range(7):
            frame = tk.Frame(modal)
            frame.grid(row=0, column=i, padx=5, sticky="nsew")

            label = tk.Label(frame, text=f"Step {i + 1}", anchor="w")
            label.pack(anchor="w")

            var = tk.StringVar(value="Averaging 1/2")

            for option in ["Averaging 1/2", "Averaging 2/3", "Averaging shape", "Averaging union"]:
                radio = tk.Radiobutton(frame, text=option, variable=var, value=option,
                                       command=lambda block_num=i + 1, v=var: update_mode(block_num, v))
                radio.pack(anchor="w")

            check_var = tk.BooleanVar(value=False)
            checkbutton = tk.Checkbutton(frame, text="Adaptive refinement", variable=check_var,
                                         command=lambda block_num=i + 1, v=check_var: update_checkbox(block_num, v))
            checkbutton.pack(anchor="w", pady=5)

        input_frame = tk.Frame(modal)
        input_frame.grid(row=1, column=0, pady=20, sticky="w")

        for j, (label_text, default_value) in enumerate([
            ("Micro width coefficient", "1.9"),
            ("Micro height coefficient", "1.7")
        ], start=1):
            label = tk.Label(input_frame, text=label_text)
            label.grid(row=j, column=0, pady=2, padx=5, sticky="w")

            entry = tk.Entry(input_frame, width=10)
            entry.insert(0, default_value)
            entry.grid(row=j, column=1, pady=2, padx=5, sticky="w")

            self.micro_th_coefficients.append(entry)

        close_button = tk.Button(modal, text="Save", command=self.__save_entry_values_command)
        close_button.grid(row=2, columnspan=7, pady=10)

    def __save_entry_values_command(self):
        self.micro_th_coefficients = [entry.get() for entry in self.micro_th_coefficients]

    def __close_app_command(self):
        self.root.destroy()

    def __reset_command(self):
        self.__reset_values()

    def __reset_values(self):
        self.active_image_name_index = 0

        self.input_files.clear()
        self.input_images.clear()

        self.step_1_grayscale_predictions.clear()
        self.step_2_grayscale_predictions.clear()
        self.step_3_grayscale_predictions.clear()
        self.step_4_grayscale_predictions.clear()
        self.step_5_grayscale_predictions.clear()
        self.step_6_grayscale_predictions.clear()
        self.step_7_grayscale_predictions.clear()
        self.step_8_grayscale_predictions.clear()
        self.step_9_grayscale_predictions.clear()
        self.step_10_grayscale_predictions.clear()
        self.step_1_avg.clear()
        self.step_1_cut.clear()
        self.step_2_avg.clear()
        self.step_2_cut.clear()
        self.step_3_avg.clear()
        self.step_4_avg.clear()
        self.step_5_avg.clear()
        self.step_6_avg.clear()
        self.step_7_avg.clear()
        self.step_8_avg.clear()
        self.step_9_avg.clear()
        self.step_10_avg.clear()

        self.step_7_cut.clear()
        self.step_8_cut.clear()
        self.step_9_cut.clear()
        self.step_10_cut.clear()

        self.step_7_diagnostic.clear()
        self.step_8_diagnostic.clear()
        self.step_9_diagnostic.clear()
        self.step_10_diagnostic.clear()

        self.diagnostic_data.clear()

        self.middle_lines.clear()
        self.th_8_centers.clear()
        self.th_9_centers.clear()
        self.th_10_centers.clear()
        self.th_11_centers.clear()

    def __on_execute_button_click_command(self):
        if len(self.input_images) == 0:
            self.__open_modal("There are no images")
        else:
            if not isinstance(self.micro_th_coefficients[0], str):
                self.micro_th_coefficients = [1.9, 1.7]

            self.__predict_step_1()
            self.__cut_after_step_1()
            self.__predict_step_2()
            self.__cut_after_step_2()
            self.__predict_step_3()
            self.__predict_step_4()
            self.__predict_step_5()
            self.__predict_step_6()
            self.__get_middle_lines()
            self.__get_vertebrae_centers_of_mass()
            self.__check_vertebrae_center_of_mass_correction_and_cut_micro()
            self.__predict_step_7()
            self.__predict_step_8()
            self.__predict_step_9()
            self.__predict_step_10()
            self.__get_diagnostic_images_and_data()
            self.__save_images()
            self.__save_diagnostic_data()
            self.__open_modal("Step 10 complete")

    def __predict_step_1(self):
        self.__init_step_1_ensemble()
        x_test = self.image_service.resize_and_get_normalized_images_from_grayscale_images(self.input_images, self.INPUT_SHAPE[:2])
        predictions = self.step_1_ensemble.predict_and_get(x_test)

        self.__clear_step_1_ensemble()

        for index, predictions_arr in enumerate(predictions):
            for prediction in predictions_arr:
                if self.refinement_using_for_steps[self.STEP_1]:
                    resized_input_image = self.image_service.resize_image(self.input_images[index], self.INPUT_SHAPE[:2])
                    refinement_image = get_refinement_mask(resized_input_image, prediction, 5)
                    self.step_1_grayscale_predictions[index].append(refinement_image)
                else:
                    self.step_1_grayscale_predictions[index].append(prediction)


        for index, predictions in enumerate(self.step_1_grayscale_predictions):
            if self.averaging_modes_for_steps[self.STEP_1] == AveragingTypes.AVERAGING_THRESHOLD_1_2:
                avg = get_combined_image_using_threshold_averaging(predictions, AveragingThresholdTypes.AVERAGING_THRESHOLD_1_2)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.input_images[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_1_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_1] == AveragingTypes.AVERAGING_THRESHOLD_2_3:
                avg = get_combined_image_using_threshold_averaging(predictions, AveragingThresholdTypes.AVERAGING_THRESHOLD_2_3)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.input_images[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_1_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_1] == AveragingTypes.AVERAGING_SHAPE:
                avg, _ = get_combined_image_using_shape_averaging(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.input_images[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_1_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_1] == AveragingTypes.AVERAGING_UNION:
                avg = get_combined_image_using_union(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.input_images[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_1_avg.append(avg_resized)

    def __cut_after_step_1(self):
        for index, mask in enumerate(self.step_1_avg):
            cent_x, cent_y = get_center_of_object(mask)
            mini_image = self.image_service.create_mini_image_v1(self.input_images[index], cent_x, cent_y)
            self.step_1_cut.append(mini_image)

    def __predict_step_2(self):
        self.__init_step_2_ensemble()
        x_test = self.image_service.resize_and_get_normalized_images_from_grayscale_images(self.step_1_cut, self.INPUT_SHAPE[:2])
        predictions = self.step_2_ensemble.predict_and_get(x_test)

        self.__clear_step_2_ensemble()

        for index, predictions_arr in enumerate(predictions):
            for prediction in predictions_arr:
                if self.refinement_using_for_steps[self.STEP_2]:
                    resized_input_image = self.image_service.resize_image(self.step_1_cut[index], self.INPUT_SHAPE[:2])
                    refinement_image = get_refinement_mask(resized_input_image, prediction, 5)
                    self.step_2_grayscale_predictions[index].append(refinement_image)
                else:
                    self.step_2_grayscale_predictions[index].append(prediction)


        for index, predictions in enumerate(self.step_2_grayscale_predictions):
            if self.averaging_modes_for_steps[self.STEP_2] == AveragingTypes.AVERAGING_THRESHOLD_1_2:
                avg = get_combined_image_using_threshold_averaging(predictions, AveragingThresholdTypes.AVERAGING_THRESHOLD_1_2)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_1_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_2_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_2] == AveragingTypes.AVERAGING_THRESHOLD_2_3:
                avg = get_combined_image_using_threshold_averaging(predictions, AveragingThresholdTypes.AVERAGING_THRESHOLD_2_3)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_1_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_2_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_2] == AveragingTypes.AVERAGING_SHAPE:
                avg, _ = get_combined_image_using_shape_averaging(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_1_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_2_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_2] == AveragingTypes.AVERAGING_UNION:
                avg = get_combined_image_using_union(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_1_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_2_avg.append(avg_resized)

    def __cut_after_step_2(self):
        self.step_2_cut = self.image_service.get_filled_th_sp_masks(self.step_2_avg, self.step_1_cut)

    def __predict_step_3(self):
        self.__init_step_3_ensemble()
        x_test = self.image_service.resize_and_get_normalized_images_from_grayscale_images(self.step_2_cut, self.INPUT_SHAPE[:2])
        predictions = self.step_3_ensemble.predict_and_get(x_test)

        self.__clear_step_3_ensemble()

        for index, predictions_arr in enumerate(predictions):
            for prediction in predictions_arr:
                if self.refinement_using_for_steps[self.STEP_3]:
                    resized_input_image = self.image_service.resize_image(self.step_2_cut[index], self.INPUT_SHAPE[:2])
                    refinement_image = get_refinement_mask(resized_input_image, prediction, 5)
                    self.step_3_grayscale_predictions[index].append(refinement_image)
                else:
                    self.step_3_grayscale_predictions[index].append(prediction)


        for index, predictions in enumerate(self.step_3_grayscale_predictions):
            if self.averaging_modes_for_steps[self.STEP_3] == AveragingTypes.AVERAGING_THRESHOLD_1_2:
                avg = get_combined_image_using_threshold_averaging(predictions, AveragingThresholdTypes.AVERAGING_THRESHOLD_1_2)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_3_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_3] == AveragingTypes.AVERAGING_THRESHOLD_2_3:
                avg = get_combined_image_using_threshold_averaging(predictions, AveragingThresholdTypes.AVERAGING_THRESHOLD_2_3)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_3_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_3] == AveragingTypes.AVERAGING_SHAPE:
                avg, _ = get_combined_image_using_shape_averaging(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_3_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_3] == AveragingTypes.AVERAGING_UNION:
                avg = get_combined_image_using_union(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_3_avg.append(avg_resized)

    def __predict_step_4(self):
        self.__init_step_4_ensemble()
        x_test = self.image_service.resize_and_get_normalized_images_from_grayscale_images(self.step_2_cut,
                                                                                           self.INPUT_SHAPE[:2])
        predictions = self.step_4_ensemble.predict_and_get(x_test)

        self.__clear_step_4_ensemble()

        for index, predictions_arr in enumerate(predictions):
            for prediction in predictions_arr:
                if self.refinement_using_for_steps[self.STEP_4]:
                    resized_input_image = self.image_service.resize_image(self.step_2_cut[index], self.INPUT_SHAPE[:2])
                    refinement_image = get_refinement_mask(resized_input_image, prediction, 5)
                    self.step_4_grayscale_predictions[index].append(refinement_image)
                else:
                    self.step_4_grayscale_predictions[index].append(prediction)

        for index, predictions in enumerate(self.step_4_grayscale_predictions):
            if self.averaging_modes_for_steps[self.STEP_4] == AveragingTypes.AVERAGING_THRESHOLD_1_2:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_1_2)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_4_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_4] == AveragingTypes.AVERAGING_THRESHOLD_2_3:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_2_3)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_4_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_4] == AveragingTypes.AVERAGING_SHAPE:
                avg, _ = get_combined_image_using_shape_averaging(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_4_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_4] == AveragingTypes.AVERAGING_UNION:
                avg = get_combined_image_using_union(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_4_avg.append(avg_resized)

    def __predict_step_5(self):
        self.__init_step_5_ensemble()
        x_test = self.image_service.resize_and_get_normalized_images_from_grayscale_images(self.step_2_cut,
                                                                                           self.INPUT_SHAPE[:2])
        predictions = self.step_5_ensemble.predict_and_get(x_test)

        self.__clear_step_5_ensemble()

        for index, predictions_arr in enumerate(predictions):
            for prediction in predictions_arr:
                if self.refinement_using_for_steps[self.STEP_5]:
                    resized_input_image = self.image_service.resize_image(self.step_2_cut[index], self.INPUT_SHAPE[:2])
                    refinement_image = get_refinement_mask(resized_input_image, prediction, 5)
                    self.step_5_grayscale_predictions[index].append(refinement_image)
                else:
                    self.step_5_grayscale_predictions[index].append(prediction)

        for index, predictions in enumerate(self.step_5_grayscale_predictions):
            if self.averaging_modes_for_steps[self.STEP_5] == AveragingTypes.AVERAGING_THRESHOLD_1_2:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_1_2)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_5_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_5] == AveragingTypes.AVERAGING_THRESHOLD_2_3:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_2_3)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_5_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_5] == AveragingTypes.AVERAGING_SHAPE:
                avg, _ = get_combined_image_using_shape_averaging(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_5_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_5] == AveragingTypes.AVERAGING_UNION:
                avg = get_combined_image_using_union(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_5_avg.append(avg_resized)

    def __predict_step_6(self):
        self.__init_step_6_ensemble()
        x_test = self.image_service.resize_and_get_normalized_images_from_grayscale_images(self.step_2_cut,
                                                                                           self.INPUT_SHAPE[:2])
        predictions = self.step_6_ensemble.predict_and_get(x_test)

        self.__clear_step_6_ensemble()

        for index, predictions_arr in enumerate(predictions):
            for prediction in predictions_arr:
                if self.refinement_using_for_steps[self.STEP_6]:
                    resized_input_image = self.image_service.resize_image(self.step_2_cut[index], self.INPUT_SHAPE[:2])
                    refinement_image = get_refinement_mask(resized_input_image, prediction, 5)
                    self.step_6_grayscale_predictions[index].append(refinement_image)
                else:
                    self.step_6_grayscale_predictions[index].append(prediction)

        for index, predictions in enumerate(self.step_6_grayscale_predictions):
            if self.averaging_modes_for_steps[self.STEP_6] == AveragingTypes.AVERAGING_THRESHOLD_1_2:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_1_2)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_6_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_6] == AveragingTypes.AVERAGING_THRESHOLD_2_3:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_2_3)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_6_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_6] == AveragingTypes.AVERAGING_SHAPE:
                avg, _ = get_combined_image_using_shape_averaging(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_6_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_6] == AveragingTypes.AVERAGING_UNION:
                avg = get_combined_image_using_union(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_2_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_6_avg.append(avg_resized)

    def __predict_step_7(self):
        self.__init_step_7_ensemble()
        x_test = self.image_service.resize_and_get_normalized_images_from_grayscale_images(self.step_7_cut,
                                                                                           self.INPUT_SHAPE[:2])
        predictions = self.step_7_ensemble.predict_and_get(x_test)

        self.__clear_step_7_ensemble()

        for index, predictions_arr in enumerate(predictions):
            for prediction in predictions_arr:
                if self.refinement_using_for_steps[self.STEP_7]:
                    resized_input_image = self.image_service.resize_image(self.step_7_cut[index], self.INPUT_SHAPE[:2])
                    refinement_image = get_refinement_mask(resized_input_image, prediction, 5)
                    self.step_7_grayscale_predictions[index].append(refinement_image)
                else:
                    self.step_7_grayscale_predictions[index].append(prediction)

        for index, predictions in enumerate(self.step_7_grayscale_predictions):
            if self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_THRESHOLD_1_2:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_1_2)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_7_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_7_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_THRESHOLD_2_3:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_2_3)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_7_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_7_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_SHAPE:
                avg, _ = get_combined_image_using_shape_averaging(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_7_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_7_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_UNION:
                avg = get_combined_image_using_union(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_7_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_7_avg.append(avg_resized)

    def __predict_step_8(self):
        self.__init_step_8_ensemble()
        x_test = self.image_service.resize_and_get_normalized_images_from_grayscale_images(self.step_8_cut,
                                                                                           self.INPUT_SHAPE[:2])
        predictions = self.step_8_ensemble.predict_and_get(x_test)

        self.__clear_step_8_ensemble()

        for index, predictions_arr in enumerate(predictions):
            for prediction in predictions_arr:
                if self.refinement_using_for_steps[self.STEP_7]:
                    resized_input_image = self.image_service.resize_image(self.step_8_cut[index], self.INPUT_SHAPE[:2])
                    refinement_image = get_refinement_mask(resized_input_image, prediction, 5)
                    self.step_8_grayscale_predictions[index].append(refinement_image)
                else:
                    self.step_8_grayscale_predictions[index].append(prediction)

        for index, predictions in enumerate(self.step_8_grayscale_predictions):
            if self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_THRESHOLD_1_2:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_1_2)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_8_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_8_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_THRESHOLD_2_3:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_2_3)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_8_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_8_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_SHAPE:
                avg, _ = get_combined_image_using_shape_averaging(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_8_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_8_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_UNION:
                avg = get_combined_image_using_union(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_8_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_8_avg.append(avg_resized)

    def __predict_step_9(self):
        self.__init_step_9_ensemble()
        x_test = self.image_service.resize_and_get_normalized_images_from_grayscale_images(self.step_9_cut,
                                                                                           self.INPUT_SHAPE[:2])
        predictions = self.step_9_ensemble.predict_and_get(x_test)

        self.__clear_step_9_ensemble()

        for index, predictions_arr in enumerate(predictions):
            for prediction in predictions_arr:
                if self.refinement_using_for_steps[self.STEP_7]:
                    resized_input_image = self.image_service.resize_image(self.step_9_cut[index], self.INPUT_SHAPE[:2])
                    refinement_image = get_refinement_mask(resized_input_image, prediction, 5)
                    self.step_9_grayscale_predictions[index].append(refinement_image)
                else:
                    self.step_9_grayscale_predictions[index].append(prediction)

        for index, predictions in enumerate(self.step_9_grayscale_predictions):
            if self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_THRESHOLD_1_2:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_1_2)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_9_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_9_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_THRESHOLD_2_3:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_2_3)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_9_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_9_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_SHAPE:
                avg, _ = get_combined_image_using_shape_averaging(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_9_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_9_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_UNION:
                avg = get_combined_image_using_union(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_9_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_9_avg.append(avg_resized)

    def __predict_step_10(self):
        self.__init_step_10_ensemble()
        x_test = self.image_service.resize_and_get_normalized_images_from_grayscale_images(self.step_10_cut,
                                                                                           self.INPUT_SHAPE[:2])
        predictions = self.step_10_ensemble.predict_and_get(x_test)

        self.__clear_step_10_ensemble()

        for index, predictions_arr in enumerate(predictions):
            for prediction in predictions_arr:
                if self.refinement_using_for_steps[self.STEP_7]:
                    resized_input_image = self.image_service.resize_image(self.step_10_cut[index], self.INPUT_SHAPE[:2])
                    refinement_image = get_refinement_mask(resized_input_image, prediction, 5)
                    self.step_10_grayscale_predictions[index].append(refinement_image)
                else:
                    self.step_10_grayscale_predictions[index].append(prediction)

        for index, predictions in enumerate(self.step_10_grayscale_predictions):
            if self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_THRESHOLD_1_2:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_1_2)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_10_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_10_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_THRESHOLD_2_3:
                avg = get_combined_image_using_threshold_averaging(predictions,
                                                                   AveragingThresholdTypes.AVERAGING_THRESHOLD_2_3)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_10_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_10_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_SHAPE:
                avg, _ = get_combined_image_using_shape_averaging(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_10_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_10_avg.append(avg_resized)

            elif self.averaging_modes_for_steps[self.STEP_7] == AveragingTypes.AVERAGING_UNION:
                avg = get_combined_image_using_union(predictions)
                avg = self.image_service.get_image_with_largest_contour(avg)

                height, width = self.step_10_cut[index].shape[:2]
                avg_resized = self.image_service.resize_image(avg, (width, height))
                self.step_10_avg.append(avg_resized)

    def __save_images(self):
        input_names = self.input_files.get_list_names()
        for i in range(len(self.input_images)):
            self.image_service.save_image(self.step_1_avg[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_1_AVG_FOLDER + input_names[i])
            self.image_service.save_image(self.step_1_cut[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_1_CUT_FOLDER + input_names[i])
            self.image_service.save_image(self.step_2_avg[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_2_AVG_FOLDER + input_names[i])
            self.image_service.save_image(self.step_2_cut[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_2_CUT_FOLDER + input_names[i])
            self.image_service.save_image(self.step_3_avg[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_3_AVG_FOLDER + input_names[i])
            self.image_service.save_image(self.step_4_avg[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_4_AVG_FOLDER + input_names[i])
            self.image_service.save_image(self.step_5_avg[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_5_AVG_FOLDER + input_names[i])
            self.image_service.save_image(self.step_6_avg[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_6_AVG_FOLDER + input_names[i])
            self.image_service.save_image(self.step_7_avg[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_7_AVG_FOLDER + input_names[i])
            self.image_service.save_image(self.step_8_avg[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_8_AVG_FOLDER + input_names[i])
            self.image_service.save_image(self.step_9_avg[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_9_AVG_FOLDER + input_names[i])
            self.image_service.save_image(self.step_10_avg[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_10_AVG_FOLDER + input_names[i])
            self.image_service.save_image(self.step_7_cut[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_7_CUT_FOLDER + input_names[i])
            self.image_service.save_image(self.step_8_cut[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_8_CUT_FOLDER + input_names[i])
            self.image_service.save_image(self.step_9_cut[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_9_CUT_FOLDER + input_names[i])
            self.image_service.save_image(self.step_10_cut[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_10_CUT_FOLDER + input_names[i])

            self.image_service.save_image(self.step_7_diagnostic[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_7_DIAGNOSTIC_FOLDER + input_names[i])
            self.image_service.save_image(self.step_8_diagnostic[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_8_DIAGNOSTIC_FOLDER + input_names[i])
            self.image_service.save_image(self.step_9_diagnostic[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_9_DIAGNOSTIC_FOLDER + input_names[i])
            self.image_service.save_image(self.step_10_diagnostic[i], self.OUTPUT_ROOT_FOLDER + self.OUTPUT_STEP_10_DIAGNOSTIC_FOLDER + input_names[i])

    def __get_diagnostic_images_and_data(self):
        image_names = self.input_files.get_list_names()

        for i, grayscale in enumerate(self.step_7_avg):
            image, text_data = self.__get_diagnostic_image_and_data(grayscale, image_names[i], "Th8")

            self.step_7_diagnostic.append(image)
            self.diagnostic_data.append(text_data)

        for i, grayscale in enumerate(self.step_8_avg):
            image, text_data = self.__get_diagnostic_image_and_data(grayscale, image_names[i], "Th9")

            self.step_8_diagnostic.append(image)
            self.diagnostic_data.append(text_data)

        for i, grayscale in enumerate(self.step_9_avg):
            image, text_data = self.__get_diagnostic_image_and_data(grayscale, image_names[i], "Th10")

            self.step_9_diagnostic.append(image)
            self.diagnostic_data.append(text_data)

        for i, grayscale in enumerate(self.step_10_avg):
            image, text_data = self.__get_diagnostic_image_and_data(grayscale, image_names[i], "Th11")

            self.step_10_diagnostic.append(image)
            self.diagnostic_data.append(text_data)

    def __get_diagnostic_image_and_data(self, grayscale, image_name, vertebra_name):
        contour = self.image_service.get_largest_contour_by_image(grayscale)

        height, width = grayscale.shape[:2]

        img_contour = self.image_service.create_empty_grayscale_image_by_image(grayscale)
        img_debug_contour = self.image_service.create_empty_grayscale_image_by_image(grayscale)
        img_contour = cv.drawContours(img_contour, [contour], 0, WHITE_COLOR, 3)
        img_debug_contour = cv.drawContours(img_debug_contour, [contour], 0, WHITE_COLOR, 3)

        rect = cv.minAreaRect(contour)
        box_width, box_height = rect[1]
        box_length = max(box_width, box_height)
        box = cv.boxPoints(rect)
        box = np.int0(box)

        start_idx = np.argmin(np.sum(box, axis=1))
        box = np.roll(box, -start_idx, axis=0)

        new_point = [int(box[2][0] - box_length), box[2][1]]

        angle_between_lines = angle_between_segments(box[3], box[2], new_point)
        # angle_between_lines = -angle_between_lines

        center = get_center_of_object(grayscale)
        center_top_point = [center[0], int(center[1] + box_length / 2)]
        center_bottom_point = [center[0], int(center[1] - box_length / 2)]

        rotated_center_top_point, rotated_center_bottom_point = rotate_segment(center_top_point, center_bottom_point,
                                                                               angle_between_lines)

        # Getting 4 areas
        # m - middle
        # t - top
        # r - right
        # b - bottom
        # l - left

        m_t_b = ((box[0] + box[1]) / 2).astype(int)
        m_b_b = ((box[2] + box[3]) / 2).astype(int)
        l_m_b = ((box[0] + box[3]) / 2).astype(int)
        r_m_b = ((box[1] + box[2]) / 2).astype(int)
        c_c_b = ((m_t_b + m_b_b) / 2).astype(int)

        l_t_b = box[0]
        r_t_b = box[1]
        r_b_b = box[2]
        l_b_b = box[3]


        is_wrong_angle = True if l_t_b[1] > r_t_b[1] else False

        if is_wrong_angle:
            angle_between_lines = -angle_between_lines

        box1 = np.array([l_t_b, m_t_b, c_c_b, l_m_b], dtype=np.int32)
        box2 = np.array([l_m_b, c_c_b, m_b_b, l_b_b], dtype=np.int32)
        box3 = np.array([c_c_b, m_b_b, r_b_b, r_m_b], dtype=np.int32)
        box4 = np.array([c_c_b, r_m_b, r_t_b, m_t_b], dtype=np.int32)

        p1_area = self.image_service.get_number_of_white_pixels_in_box(box1, grayscale)
        p2_area = self.image_service.get_number_of_white_pixels_in_box(box2, grayscale)
        p3_area = self.image_service.get_number_of_white_pixels_in_box(box3, grayscale)
        p4_area = self.image_service.get_number_of_white_pixels_in_box(box4, grayscale)

        # Getting O hatch, O two hatches, O1, O2, O3, O4

        F = self.image_service.get_intersection_point_between_left_right_sides_and_contour(c_c_b, m_t_b, img_contour, 255)
        K = self.image_service.get_intersection_point_between_left_right_sides_and_contour(c_c_b, m_b_b, img_contour, 255)

        F_C_distance = calculate_distance(F, c_c_b)
        C_K_distance = calculate_distance(c_c_b, K)

        if C_K_distance * 2 < F_C_distance:
            K = m_b_b

        o_one_hatch = ((F + c_c_b) / 2).astype(int)
        o_two_hatch = ((K + c_c_b) / 2).astype(int)

        o_1_distance = p1_area / calculate_distance(c_c_b, F)
        o_2_distance = p2_area / calculate_distance(c_c_b, K)
        o_3_distance = p3_area / calculate_distance(c_c_b, K)
        o_4_distance = p4_area / calculate_distance(c_c_b, F)

        o_1 = calculate_new_point(o_one_hatch, angle_between_lines, -o_1_distance)
        o_2 = calculate_new_point(o_two_hatch, angle_between_lines, -o_2_distance)
        o_3 = calculate_new_point(o_two_hatch, angle_between_lines, o_3_distance)
        o_4 = calculate_new_point(o_one_hatch, angle_between_lines, o_4_distance)

        # Getting S1, S2, S3, S4

        s_1 = calculate_new_point(o_one_hatch, angle_between_lines, -o_1_distance * 1.6)
        if s_1[0] < 0:
            s_1[0] = s_1[0] + abs(s_1[0]) + 1
        s_1 = self.image_service.get_intersection_point_between_left_right_sides_and_contour(o_one_hatch, s_1, img_contour, 255)

        s_2 = calculate_new_point(o_two_hatch, angle_between_lines, -o_2_distance * 1.6)
        s_2 = self.image_service.get_intersection_point_between_left_right_sides_and_contour(o_two_hatch, s_2, img_contour, 255)

        s_3 = calculate_new_point(o_two_hatch, angle_between_lines, o_3_distance * 1.6)
        s_3 = self.image_service.get_intersection_point_between_left_right_sides_and_contour(o_two_hatch, s_3, img_contour, 255)

        s_4 = calculate_new_point(o_one_hatch, angle_between_lines, o_4_distance * 1.6)
        s_4 = self.image_service.get_intersection_point_between_left_right_sides_and_contour(o_one_hatch, s_4, img_contour, 255)

        # Getting P1, P2, P3, P4 heights
        p1_height = p4_height = calculate_distance(F, c_c_b)
        p2_height = p3_height = calculate_distance(K, c_c_b)

        # Getting S1, S2, S3, S4 distances
        if s_1 is None:
            s_1_distance = 0
        else:
            s_1_distance = calculate_distance(o_one_hatch, s_1)

        if s_2 is None:
            s_2_distance = 0
        else:
            s_2_distance = calculate_distance(o_two_hatch, s_2)

        if s_3 is None:
            s_3_distance = 0
        else:
            s_3_distance = calculate_distance(o_two_hatch, s_3)

        if s_4 is None:
            s_4_distance = 0
        else:
            s_4_distance = calculate_distance(o_one_hatch, s_4)

        # Getting A, B, C, D, F, K

        eighty_percent = 0.8
        seventy_five_percent = 0.75

        A = 0
        B = 0
        C = 0
        D = 0

        F = self.image_service.get_intersection_point_between_left_right_sides_and_contour(c_c_b, m_t_b, img_contour, 255)
        K = self.image_service.get_intersection_point_between_left_right_sides_and_contour(c_c_b, m_b_b, img_contour, 255)

        # TODO если s_*_new или o_*_new не за пределами контура то точка на контуре не находится. Нужно увиличить  коэффициент dist_coeff
        dist_coeff = 2.5

        s_1_debug = None

        # Part 6
        if (s_1_distance < o_1_distance) and s_1_distance != 0:
            s_1_new_distance = eighty_percent * s_1_distance
            s_1_new = calculate_new_point(c_c_b, angle_between_lines, -s_1_new_distance)

            s_1_debug = s_1_new
            cv.circle(img_debug_contour, s_1_new, 3, (155, 155, 155), 3)
            perpendicular_1, _ = get_perpendicular_line(c_c_b, s_1_new, s_1_new, p1_height * dist_coeff)
            A = self.image_service.get_intersection_point_between_left_right_sides_and_contour(s_1_new, perpendicular_1, img_contour, 255)
        else:
            o_1_new_distance = eighty_percent * o_1_distance
            o_1_new = calculate_new_point(c_c_b, angle_between_lines, -o_1_new_distance)

            s_1_debug = o_1_new
            cv.circle(img_debug_contour, o_1_new, 3, (155, 155, 155), 3)
            perpendicular_1, _ = get_perpendicular_line(c_c_b, o_1_new, o_1_new, p1_height * dist_coeff)
            A = self.image_service.get_intersection_point_between_left_right_sides_and_contour(o_1_new, perpendicular_1, img_contour, 255)

        if (s_2_distance < o_2_distance) and s_2_distance != 0:
            s_2_new_distance = eighty_percent * s_2_distance
            s_2_new = calculate_new_point(c_c_b, angle_between_lines, -s_2_new_distance)
            cv.circle(img_debug_contour, s_2_new, 3, (155, 155, 155), 3)
            _, perpendicular_2 = get_perpendicular_line(c_c_b, s_2_new, s_2_new, p2_height * dist_coeff)
            B = self.image_service.get_intersection_point_between_left_right_sides_and_contour(s_2_new, perpendicular_2, img_contour, 255)
        else:
            o_2_new_distance = eighty_percent * o_2_distance
            o_2_new = calculate_new_point(c_c_b, angle_between_lines, -o_2_new_distance)
            cv.circle(img_debug_contour, o_2_new, 3, (155, 155, 155), 3)
            _, perpendicular_2 = get_perpendicular_line(c_c_b, o_2_new, o_2_new, p2_height * dist_coeff)
            B = self.image_service.get_intersection_point_between_left_right_sides_and_contour(o_2_new, perpendicular_2, img_contour, 255)

        if (s_3_distance < o_3_distance) and s_3_distance != 0:
            s_3_new_distance = seventy_five_percent * s_3_distance
            s_3_new = calculate_new_point(c_c_b, angle_between_lines, s_3_new_distance)
            cv.circle(img_debug_contour, s_3_new, 3, (155, 155, 155), 3)
            perpendicular_3, _ = get_perpendicular_line(c_c_b, s_3_new, s_3_new, p3_height * dist_coeff)
            C = self.image_service.get_intersection_point_between_left_right_sides_and_contour(s_3_new, perpendicular_3, img_contour, 255)
        else:
            o_3_new_distance = seventy_five_percent * o_3_distance
            o_3_new = calculate_new_point(c_c_b, angle_between_lines, o_3_new_distance)
            cv.circle(img_debug_contour, o_3_new, 3, (155, 155, 155), 3)
            perpendicular_3, _ = get_perpendicular_line(c_c_b, o_3_new, o_3_new, p3_height * dist_coeff)
            C = self.image_service.get_intersection_point_between_left_right_sides_and_contour(o_3_new, perpendicular_3, img_contour, 255)

        if (s_4_distance < o_4_distance) and s_4_distance:
            s_4_new_distance = eighty_percent * s_4_distance
            s_4_new = calculate_new_point(c_c_b, angle_between_lines, s_4_new_distance)
            cv.circle(img_debug_contour, s_4_new, 3, (155, 155, 155), 3)
            _, perpendicular_4 = get_perpendicular_line(c_c_b, s_4_new, s_4_new, p4_height * dist_coeff)
            D = self.image_service.get_intersection_point_between_left_right_sides_and_contour(s_4_new, perpendicular_4, img_contour, 255)
        else:
            o_4_new_distance = eighty_percent * o_4_distance
            o_4_new = calculate_new_point(c_c_b, angle_between_lines, o_4_new_distance)
            cv.circle(img_debug_contour, o_4_new, 3, (155, 155, 155), 3)
            _, perpendicular_4 = get_perpendicular_line(c_c_b, o_4_new, o_4_new, p4_height * dist_coeff)
            D = self.image_service.get_intersection_point_between_left_right_sides_and_contour(o_4_new, perpendicular_4, img_contour, 255)

        ##################
        #################

        cv.circle(img_debug_contour, s_1, 3, (55, 55, 55), 3)
        cv.circle(img_debug_contour, s_2, 3, (55, 55, 55), 3)
        cv.circle(img_debug_contour, s_3, 3, (55, 55, 55), 3)
        cv.circle(img_debug_contour, s_4, 3, (55, 55, 55), 3)

        cv.circle(img_debug_contour, F, 3, (55, 55, 55), 3)
        cv.circle(img_debug_contour, K, 3, (55, 55, 55), 3)

        cv.circle(img_debug_contour, perpendicular_1, 6, (55, 55, 55), 3)
        cv.circle(img_debug_contour, perpendicular_2, 6, (55, 55, 55), 3)
        cv.circle(img_debug_contour, perpendicular_3, 6, (55, 55, 55), 3)
        cv.circle(img_debug_contour, perpendicular_4, 6, (55, 55, 55), 3)

        cv.circle(img_debug_contour, A, 3, (55, 55, 55), 3)
        cv.circle(img_debug_contour, B, 3, (55, 55, 55), 3)
        cv.circle(img_debug_contour, C, 3, (55, 55, 55), 3)
        cv.circle(img_debug_contour, D, 3, (55, 55, 55), 3)

        # show_image(img_debug_contour)

        # Drawing
        img = self.image_service.grayscale_to_rgb(grayscale)

        cv.line(img, A, B, BLUE_COLOR, 2)
        cv.line(img, F, K, RED_COLOR, 2)
        cv.line(img, C, D, GREEN_COLOR, 2)

        try:
            left_distance = calculate_distance(A, B)
            middle_distance = calculate_distance(F, K)
            right_distance = calculate_distance(C, D)
            ap = left_distance / right_distance
            mp = middle_distance / right_distance
        except:
            left_distance = 0
            middle_distance = 0
            right_distance = 0
            ap = 0
            mp = 0

        data = [image_name, vertebra_name, left_distance, middle_distance, right_distance, ap, mp]

        return img, data

    def __save_diagnostic_data(self):
        init_str = "Name Vertebrae AVH MVH PVH AVH/PVH MVH/ PVH"
        append_to_file(self.OUTPUT_ROOT_FOLDER + self.OUTPUT_DIAGNOSTIC_FILE, init_str)

        for s in self.diagnostic_data:
            data = array_to_string(s)
            append_to_file(self.OUTPUT_ROOT_FOLDER + self.OUTPUT_DIAGNOSTIC_FILE, data)


    def __get_middle_lines(self):
        for index, mask in enumerate(self.step_2_avg):
            mask_without_artefacts = self.image_service.delete_artefact_vertically(mask)
            self.middle_lines.append(self.get_middle_lines_after_extrapolation(mask_without_artefacts))

    def get_middle_lines_after_extrapolation(self, image):
        contour = self.image_service.get_largest_contour_by_image(image)

        image = self.image_service.create_empty_grayscale_image_by_image(image)
        cv.drawContours(image, [contour], 0, WHITE_COLOR, 1)

        rect = cv.minAreaRect(contour)
        box = cv.boxPoints(rect)
        box = np.int0(box)

        start_idx = np.argmin(np.sum(box, axis=1))
        box = np.roll(box, -start_idx, axis=0)

        center_x = np.mean(box[:, 0])
        center_y = np.mean(box[:, 1])

        scale = 30 / np.linalg.norm(box[0] - box[2])
        box = np.int0(box + (box - [center_x, center_y]) * scale)

        num_points_left = max(abs(box[0][0] - box[3][0]), abs(box[0][1] - box[3][1]))
        num_points_right = max(abs(box[1][0] - box[2][0]), abs(box[1][1] - box[2][1]))
        num_points = max(num_points_left, num_points_right)

        x_values_left = np.linspace(box[0][0], box[3][0], num_points, dtype=int)
        y_values_left = np.linspace(box[0][1], box[3][1], num_points, dtype=int)
        left_side_points = np.column_stack((x_values_left, y_values_left))

        x_values_right = np.linspace(box[1][0], box[2][0], num_points, dtype=int)
        y_values_right = np.linspace(box[1][1], box[2][1], num_points, dtype=int)
        right_side_points = np.column_stack((x_values_right, y_values_right))

        intersections = []
        for i in range(len(left_side_points)):
            left_point, right_point = self.get_intersection_points_between_sides_of_contour(left_side_points[i],
                                                                                                   right_side_points[i],
                                                                                                   image,
                                                                                                   255)
            if left_point is not None and right_point is not None:
                intersections.append([left_point, right_point])


        summ = 0

        for points in intersections:
            summ += calculate_distance(points[0], points[1])

        avg_length = summ / len(intersections)

        filtered_intersections = []

        for points in intersections:
            distance = calculate_distance(points[0], points[1])
            if distance > (avg_length / 1.5):
                filtered_intersections.append(points)

        midpoints = []

        for points in filtered_intersections:
            midpoint = [(points[0][0] + points[1][0]) // 2, (points[0][1] + points[1][1]) // 2]
            midpoints.append(midpoint)

        n = len(midpoints)
        start_index = int(n * 0.15)
        end_index = int(n * 0.85)

        midpoints = midpoints[start_index:end_index]

        unique_midpoints = []
        seen_y = set()

        for item in midpoints:
            y = item[1]
            if y not in seen_y:
                unique_midpoints.append(item)
                seen_y.add(y)

        approximated_midpoints = approximate_points_vertical(unique_midpoints, 2)

        arr_top, arr_down = split_into_2_arrays(approximated_midpoints)

        extrapolated_down = vertical_extrapolation_down(arr_down, 2)
        extrapolated_top = vertical_extrapolation_top(arr_top, 2)

        middle_line_points = np.concatenate((extrapolated_top, extrapolated_down, approximated_midpoints), axis=0)

        return middle_line_points

    def get_intersection_points_between_sides_of_contour(self, left_point, right_point, image, contour_color):
        num_points = max(abs(right_point[0] - left_point[0]), abs(right_point[1] - left_point[1]))
        x_values = np.linspace(left_point[0], right_point[0], num_points, dtype=int)
        y_values = np.linspace(left_point[1], right_point[1], num_points, dtype=int)

        intersection_points = []

        for x, y in zip(x_values, y_values):
            if x < image.shape[1] and y < image.shape[0]:
                if image[y, x] == contour_color:
                    intersection_points.append([x, y])

        if len(intersection_points) == 0 or len(intersection_points) == 1:
            return None, None
        else:
            return intersection_points[0], intersection_points[-1]

    def __get_vertebrae_centers_of_mass(self):
        for index, mask in enumerate(self.step_3_avg):
            one_object_mask = self.image_service.get_image_with_largest_contour(mask)
            th8_center = get_center_of_object(one_object_mask)
            self.th_8_centers[index] = th8_center

        for index, mask in enumerate(self.step_4_avg):
            one_object_mask = self.image_service.get_image_with_largest_contour(mask)
            th9_center = get_center_of_object(one_object_mask)
            self.th_9_centers[index] = th9_center

        for index, mask in enumerate(self.step_5_avg):
            one_object_mask = self.image_service.get_image_with_largest_contour(mask)
            th10_center = get_center_of_object(one_object_mask)
            self.th_10_centers[index] = th10_center

        for index, mask in enumerate(self.step_6_avg):
            one_object_mask = self.image_service.get_image_with_largest_contour(mask)
            th11_center = get_center_of_object(one_object_mask)
            self.th_11_centers[index] = th11_center

    def __check_vertebrae_center_of_mass_correction_and_cut_micro(self):
        for index in range(len(self.input_images)):
            spine_line = self.middle_lines[index]

            th8_center = self.th_8_centers[index]
            th9_center = self.th_9_centers[index]
            th10_center = self.th_10_centers[index]
            th11_center = self.th_11_centers[index]

            th8_center = closest_point(th8_center, spine_line)
            th9_center = closest_point(th9_center, spine_line)
            th10_center = closest_point(th10_center, spine_line)
            th11_center = closest_point(th11_center, spine_line)

            th11_th10_distance = calculate_distance(th11_center, th10_center)
            th10_th9_distance = calculate_distance(th10_center, th9_center)
            th9_th8_distance = calculate_distance(th9_center, th8_center)

            distance_1 = th11_th10_distance
            distance_2 = th10_th9_distance
            distance_3 = th9_th8_distance

            is_distance_correct = self.__is_distances_between_points_correct(distance_3, distance_2, distance_1)

            if not is_distance_correct:
                v8_without_artefacts = self.image_service.delete_artefact_vertically(self.step_3_avg[index].copy())
                v8_without_artefacts = self.image_service.delete_artefact_horizontally(v8_without_artefacts.copy())

                v9_without_artefacts = self.image_service.delete_artefact_vertically(self.step_4_avg[index].copy())
                v9_without_artefacts = self.image_service.delete_artefact_horizontally(v9_without_artefacts.copy())

                v10_without_artefacts = self.image_service.delete_artefact_vertically(self.step_5_avg[index].copy())
                v10_without_artefacts = self.image_service.delete_artefact_horizontally(v10_without_artefacts.copy())

                v11_without_artefacts = self.image_service.delete_artefact_vertically(self.step_6_avg[index].copy())
                v11_without_artefacts = self.image_service.delete_artefact_horizontally(v11_without_artefacts.copy())

                th8_new_center = get_center_of_object(v8_without_artefacts)
                th9_new_center = get_center_of_object(v9_without_artefacts)
                th10_new_center = get_center_of_object(v10_without_artefacts)
                th11_new_center = get_center_of_object(v11_without_artefacts)

                th8_new_center = closest_point(th8_new_center, spine_line)
                th9_new_center = closest_point(th9_new_center, spine_line)
                th10_new_center = closest_point(th10_new_center, spine_line)
                th11_new_center = closest_point(th11_new_center, spine_line)

                th11_th10_distance = calculate_distance(th11_new_center, th10_new_center)
                th10_th9_distance = calculate_distance(th10_new_center, th9_new_center)
                th9_th8_distance = calculate_distance(th9_new_center, th8_new_center)

                distance_1 = th11_th10_distance
                distance_2 = th10_th9_distance
                distance_3 = th9_th8_distance


                th8_new_center, th9_new_center, th10_new_center, th11_new_center = \
                    self.__check_correct_distances_between_vertebrae(distance_1, distance_2, distance_3,
                                                                     th8_new_center, th9_new_center, th10_new_center,
                                                                     th11_new_center)

                th11_th10_distance = calculate_distance(th11_new_center, th10_new_center)
                th10_th9_distance = calculate_distance(th10_new_center, th9_new_center)
                th9_th8_distance = calculate_distance(th9_new_center, th8_new_center)

                new_distance_1 = th11_th10_distance
                new_distance_2 = th10_th9_distance
                new_distance_3 = th9_th8_distance

                # Move vertebrae horizontally
                th8_new_center = closest_point(th8_new_center, spine_line)
                th9_new_center = closest_point(th9_new_center, spine_line)
                th10_new_center = closest_point(th10_new_center, spine_line)
                th11_new_center = closest_point(th11_new_center, spine_line)


                th8_crop, th9_crop, th10_crop, th11_crop = self.__create_crop_vertebrae(th8_new_center, th9_new_center,
                                                                                 th10_new_center, th11_new_center,
                                                                                 max(new_distance_1, new_distance_2,
                                                                                     new_distance_3), self.step_1_cut[index])

                self.step_7_cut[index] = th8_crop.copy()
                self.step_8_cut[index] = th9_crop.copy()
                self.step_9_cut[index] = th10_crop.copy()
                self.step_10_cut[index] = th11_crop.copy()

            else:
                th8_crop, th9_crop, th10_crop, th11_crop = self.__create_crop_vertebrae(th8_center, th9_center, th10_center,
                                                                                 th11_center,
                                                                                 max(distance_1, distance_2,
                                                                                     distance_3), self.step_1_cut[index])


                self.step_7_cut[index] = th8_crop.copy()
                self.step_8_cut[index] = th9_crop.copy()
                self.step_9_cut[index] = th10_crop.copy()
                self.step_10_cut[index] = th11_crop.copy()

    def __is_distances_between_points_correct(self, th9_th8_distance, th10_th9_distance, th11_th10_distance):
        counter = 0
        if th11_th10_distance > th10_th9_distance:
            if 1.19 * th10_th9_distance > th11_th10_distance:
                counter = counter + 1

        if th10_th9_distance > th9_th8_distance:
            if 1.19 * th9_th8_distance > th10_th9_distance:
                counter = counter + 1

        if th11_th10_distance < th10_th9_distance:
            if 1.08 * th11_th10_distance > th10_th9_distance:
                counter = counter + 1

        if th10_th9_distance < th9_th8_distance:
            if 1.08 * th10_th9_distance > th9_th8_distance:
                counter = counter + 1

        return counter >= 2

    def __check_correct_distances_between_vertebrae(self, distance_1, distance_2, distance_3,
                                                    th8_center, th9_center, th10_center, th11_center):
        # Case 5
        if distance_bigger_other_distance_abnormal(distance_1, distance_2) and distance_bigger_other_distance_abnormal(
                distance_2, distance_3):

            new_distance_1 = int(1.094 * distance_2)
            new_distance_3 = int(0.925 * distance_2)

            th8_new = [th9_center[0], th9_center[1] - new_distance_3]
            th11_new = [th10_center[0], th10_center[1] + new_distance_1]

            th8_center = th8_new
            th11_center = th11_new


        # Case 6 missing

        # Case 7
        elif distance_bigger_other_distance_abnormal(distance_1, distance_2) and distance_bigger_other_distance_normal(
                distance_2, distance_3):
            if not (distance_1 - 1.19 * distance_2) / distance_1 < 0.05:
                new_distance_1 = int(1.094 * distance_2)

                th11_new = [th10_center[0], th10_center[1] + new_distance_1]

                th11_center = th11_new


        # Case 8
        elif distance_bigger_other_distance_abnormal(distance_1,
                                                     distance_2) and distance_smaller_other_distance_abnormal(
                distance_2, distance_3):

            if 1.5 * distance_2 > min([distance_1, distance_3]):
                new_distance_1 = int(1.094 * distance_2)
                new_distance_3 = int(0.925 * distance_2)

                th8_new = [th9_center[0], th9_center[1] - new_distance_3]
                th11_new = [th10_center[0], th10_center[1] + new_distance_1]

                th8_center = th8_new
                th11_center = th11_new

            elif 1.5 * distance_2 < min([distance_1, distance_3]):
                if distance_1 == min(distance_1, distance_3):
                    new_distance_2 = int(0.914 * distance_1)
                    new_distance_3 = int(0.925 * new_distance_2)


                    th9_new = [th10_center[0], th10_center[1] - new_distance_2]
                    th8_new = [th9_new[0], th9_new[1] - new_distance_3]

                    th9_center = th9_new
                    th8_center = th8_new

                elif distance_3 == min(distance_1, distance_3):
                    new_distance_2 = int(1.081 * 3)
                    new_distance_1 = int(1.094 * new_distance_2)

                    th10_new = [th9_center[0], th9_center[1] + new_distance_2]
                    th11_new = [th10_new[0], th10_new[1] + new_distance_1]

                    th10_center = th10_new
                    th11_center = th11_new


        # Case 9
        elif distance_bigger_other_distance_normal(distance_1, distance_2) and distance_smaller_other_distance_abnormal(
                distance_2, distance_3):
            if not (distance_3 - 1.08 * distance_2) / distance_3 < 0.05:
                new_distance_3 = int(0.925 * distance_2)

                th8_new = [th9_center[0], th9_center[1] - new_distance_3]

                th8_center = th8_new

        # Case 10 missing

        # Case 11
        elif distance_smaller_other_distance_abnormal(distance_1,
                                                      distance_2) and distance_bigger_other_distance_abnormal(
                distance_2, distance_3):
            if distance_2 < 1.4 * min([distance_1, distance_3]):
                if distance_3 == min([distance_1, distance_3]):
                    new_distance_2 = int(1.081 * distance_3)
                    new_distance_1 = int(1.094 * new_distance_2)

                    th10_new = [th9_center[0], th9_center[1] + new_distance_2]
                    th11_new = [th10_new[0], th10_new[1] + new_distance_1]

                    th10_center = th10_new
                    th11_center = th11_new

                elif distance_1 == min([distance_1, distance_3]):
                    new_distance_2 = int(0.914 * distance_1)
                    new_distance_3 = int(0.925 * new_distance_2)

                    th9_new = [th10_center[0], th10_center[1] - new_distance_2]
                    th8_new = [th9_new[0], th9_new[1] - new_distance_3]

                    th9_center = th9_new
                    th8_center = th8_new

            elif distance_2 > 1.4 * min([distance_1, distance_3]):
                new_distance_2 = int((distance_1 + distance_3) / 2)
                new_distance_3 = int(0.925 * new_distance_2)

                th9_new = [th10_center[0], th10_center[1] - new_distance_2]
                th8_new = [th9_new[0], th9_new[1] - new_distance_3]

                th9_center = th9_new
                th8_center = th8_new





        # Case 12

        # Case 13
        elif distance_smaller_other_distance_abnormal(distance_1, distance_2) and distance_bigger_other_distance_normal(
                distance_2, distance_3):
            if not (distance_2 - 1.08 * distance_1) / distance_2 < 0.05:
                new_distance_2 = int(0.914 * distance_1)
                new_distance_3 = int(0.925 * new_distance_2)

                th9_new = [th10_center[0], th10_center[1] - new_distance_2]
                th8_new = [th9_new[0], th9_new[1] - new_distance_3]

                th9_center = th9_new
                th8_center = th8_new

        # Case 14
        elif distance_smaller_other_distance_abnormal(distance_1,
                                                      distance_2) and distance_smaller_other_distance_abnormal(
                distance_2, distance_3):
            if ((distance_2 - 1.08 * distance_1) / distance_2) < 0.05 < (
                    (distance_3 - 1.08 * distance_2) / distance_3):

                new_distance_3 = int(0.925 * distance_2)

                th8_new = [th9_center[0], th9_center[1] - new_distance_3]

                th8_center = th8_new

            elif ((distance_2 - 1.08 * distance_1) / distance_2) > 0.05 > (
                    (distance_3 - 1.08 * distance_2) / distance_3):

                new_distance_2 = int(0.914 * distance_1)
                new_distance_3 = int(0.925 * new_distance_2)

                th9_new = [th10_center[0], th10_center[1] - new_distance_2]
                th8_new = [th9_new[0], th9_new[1] - new_distance_3]

                th9_center = th9_new
                th8_center = th8_new

            elif ((distance_2 - 1.08 * distance_1) / distance_2) > 0.05 and (
                    (distance_3 - 1.08 * distance_2) / distance_3) > 0.05:
                new_distance_1 = int(1.094 * distance_2)
                new_distance_3 = int(0.925 * distance_2)

                th8_new = [th9_center[0], th9_center[1] - new_distance_3]
                th11_new = [th10_center[0], th10_center[1] + new_distance_1]

                th8_center = th8_new
                th11_center = th11_new


        # Case 15
        elif distance_smaller_other_distance_normal(distance_1,
                                                    distance_2) and distance_smaller_other_distance_abnormal(
                distance_2, distance_3):
            new_distance_3 = int(0.925 * distance_2)

            th8_new = [th9_center[0], th9_center[1] - new_distance_3]

            th8_center = th8_new


        # Case 16
        elif distance_smaller_other_distance_abnormal(distance_1,
                                                      distance_2) and distance_smaller_other_distance_normal(
                distance_2, distance_3):
            new_distance_2 = int(0.914 * distance_1)
            new_distance_3 = int(0.925 * new_distance_2)

            th9_new = [th10_center[0], th10_center[1] - new_distance_2]
            th8_new = [th9_new[0], th9_new[1] - new_distance_3]

            th9_center = th9_new
            th8_center = th8_new

        return th8_center, th9_center, th10_center, th11_center

    def __create_crop_vertebrae(self, th8_c, th9_c, th10_c, th11_c, dist, input_image):
        coeff = 1.0
        width_coef = float(self.micro_th_coefficients[0])
        height_coef = float(self.micro_th_coefficients[1])
        width = dist * coeff * width_coef
        height = dist * coeff * height_coef
        th8_cropped = self.image_service.create_mini_image_v2(input_image, th8_c[0], th8_c[1], width, height)
        th9_cropped = self.image_service.create_mini_image_v2(input_image, th9_c[0], th9_c[1], width, height)
        th10_cropped = self.image_service.create_mini_image_v2(input_image, th10_c[0], th10_c[1], width, height)
        th11_cropped = self.image_service.create_mini_image_v2(input_image, th11_c[0], th11_c[1], width, height)

        return th8_cropped, th9_cropped, th10_cropped, th11_cropped
    def __init_weights_paths(self):
        self.step_1_weights_file_paths.add_files_from_directory(self.WEIGHTS_STEP_1)
        self.step_2_weights_file_paths.add_files_from_directory(self.WEIGHTS_STEP_2)
        self.step_3_weights_file_paths.add_files_from_directory(self.WEIGHTS_STEP_3)
        self.step_4_weights_file_paths.add_files_from_directory(self.WEIGHTS_STEP_4)
        self.step_5_weights_file_paths.add_files_from_directory(self.WEIGHTS_STEP_5)
        self.step_6_weights_file_paths.add_files_from_directory(self.WEIGHTS_STEP_6)
        self.step_7_weights_file_paths.add_files_from_directory(self.WEIGHTS_STEP_7)

    def __init_ensembles(self):

        self.step_2_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES, self.step_2_weights_file_paths.get_list_paths())
        self.step_3_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES, self.step_3_weights_file_paths.get_list_paths())
        self.step_4_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES, self.step_4_weights_file_paths.get_list_paths())
        self.step_5_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES, self.step_5_weights_file_paths.get_list_paths())
        self.step_6_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES, self.step_6_weights_file_paths.get_list_paths())
        self.step_7_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES, self.step_7_weights_file_paths.get_list_paths())


        self.step_2_ensemble.create()
        self.step_3_ensemble.create()
        self.step_4_ensemble.create()
        self.step_5_ensemble.create()
        self.step_6_ensemble.create()
        self.step_7_ensemble.create()

    def __init_step_1_ensemble(self):
        self.step_1_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES,
                                        self.step_1_weights_file_paths.get_list_paths())
        self.step_1_ensemble.create()

    def __clear_step_1_ensemble(self):
        self.step_1_ensemble = None
        K.clear_session()
        gc.collect()

    def __init_step_2_ensemble(self):
        self.step_2_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES,
                                        self.step_2_weights_file_paths.get_list_paths())
        self.step_2_ensemble.create()

    def __clear_step_2_ensemble(self):
        self.step_2_ensemble = None
        K.clear_session()
        gc.collect()

    def __init_step_3_ensemble(self):
        self.step_3_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES,
                                        self.step_3_weights_file_paths.get_list_paths())
        self.step_3_ensemble.create()

    def __clear_step_3_ensemble(self):
        self.step_3_ensemble = None
        K.clear_session()
        gc.collect()

    def __init_step_4_ensemble(self):
        self.step_4_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES,
                                        self.step_4_weights_file_paths.get_list_paths())
        self.step_4_ensemble.create()

    def __clear_step_4_ensemble(self):
        self.step_4_ensemble = None
        K.clear_session()
        gc.collect()

    def __init_step_5_ensemble(self):
        self.step_5_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES,
                                        self.step_5_weights_file_paths.get_list_paths())
        self.step_5_ensemble.create()

    def __clear_step_5_ensemble(self):
        self.step_5_ensemble = None
        K.clear_session()
        gc.collect()

    def __init_step_6_ensemble(self):
        self.step_6_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES,
                                        self.step_6_weights_file_paths.get_list_paths())
        self.step_6_ensemble.create()

    def __clear_step_6_ensemble(self):
        self.step_6_ensemble = None
        K.clear_session()
        gc.collect()

    def __init_step_7_ensemble(self):
        self.step_7_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES,
                                        self.step_7_weights_file_paths.get_list_paths())
        self.step_7_ensemble.create()

    def __clear_step_7_ensemble(self):
        self.step_7_ensemble = None
        K.clear_session()
        gc.collect()

    def __init_step_8_ensemble(self):
        self.step_8_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES,
                                        self.step_7_weights_file_paths.get_list_paths())
        self.step_8_ensemble.create()

    def __clear_step_8_ensemble(self):
        self.step_8_ensemble = None
        K.clear_session()
        gc.collect()

    def __init_step_9_ensemble(self):
        self.step_9_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES,
                                        self.step_7_weights_file_paths.get_list_paths())
        self.step_9_ensemble.create()

    def __clear_step_9_ensemble(self):
        self.step_9_ensemble = None
        K.clear_session()
        gc.collect()

    def __init_step_10_ensemble(self):
        self.step_10_ensemble = Ensemble(self.NUM_MODELS_IN_ENSEMBLE, self.INPUT_SHAPE, self.NUM_OF_CLASSES,
                                        self.step_7_weights_file_paths.get_list_paths())
        self.step_10_ensemble.create()

    def __clear_step_10_ensemble(self):
        self.step_10_ensemble = None
        K.clear_session()
        gc.collect()