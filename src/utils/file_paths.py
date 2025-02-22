class FilePaths:
    def __init__(self):
        self.files = {}  # Словарь, где ключ — имя файла, значение — путь к файлу

    def add_file(self, path):
        file_name = self.get_file_name(path)
        self.files[file_name] = path  # Добавляем имя файла как ключ и путь как значение

    def get_file_name(self, path):
        return path.split("/")[-1]  # Извлекаем имя файла из пути

    def __str__(self):
        return f"Files: {self.files}"