import os

class FilePaths:
    def __init__(self):
        self.__files = {}

    def add_files_from_directory(self, directory_path):
        for root, _, files in os.walk(directory_path):
            for file in files:
                full_path = os.path.join(root, file)
                self.add_file(full_path)

    def add_files_from_paths(self, paths):
        for path in paths:
            self.add_file(path)

    def add_file(self, file_path):
        file_name = self.get_name_from_path(file_path)
        self.__files[file_name] = file_path

    def get_name_from_path(self, file_path):
        return os.path.basename(file_path)

    def get_file_path(self, file_name):
        return self.__files.get(file_name, None)

    def get_list_names(self):
        return list(self.__files.keys())

    def get_list_paths(self):
        return list(self.__files.values())

    def get_size(self):
        return len(self.__files)

    def clear(self):
        self.__files.clear()

    def __str__(self):
        return '\n'.join(f"{name}: {path}" for name, path in self.__files.items())