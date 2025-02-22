import os

def create_folder(parent_path, folder_name):
    path = os.path.join(parent_path, folder_name)
    os.makedirs(path, exist_ok=True)

def create_folders(parent_path, folder_names):
    for folder_name in folder_names:
        path = os.path.join(parent_path, folder_name)
        os.makedirs(path, exist_ok=True)