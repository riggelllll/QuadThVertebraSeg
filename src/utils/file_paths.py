import os

class FilePaths:
    def __init__(self):
        self.files = {}

    def add_files_from_directory(self, directory_path):
        for root, _, files in os.walk(directory_path):
            for file in files:
                full_path = os.path.join(root, file)
                self.add_file(full_path)

    def add_file(self, file_path):
        file_name = self.get_name_from_path(file_path)
        self.files[file_name] = file_path

    def get_name_from_path(self, file_path):
        return os.path.basename(file_path)

    def get_file_path(self, file_name):
        return self.files.get(file_name, None)

    def get_list_names(self):
        return list(self.files.keys())

    def get_list_paths(self):
        return list(self.files.values())

    def __str__(self):
        return '\n'.join(f"{name}: {path}" for name, path in self.files.items())