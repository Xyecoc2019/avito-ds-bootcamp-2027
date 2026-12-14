
import os
from pathlib import Path

# Корневая папка проекта
PROJECT_DIR = Path(__file__).resolve().parent

# Директории проекта
CACHE = str(PROJECT_DIR / "cache")
OUTPUT_DIR = os.environ.get(
    "AVITO_OUTPUT_DIR",
    str(PROJECT_DIR / "out")
)

# Путь к датасету.
# Можно переопределить переменной окружения AVITO_DATA_DIR.
DATA_DIR = os.environ.get(
    "AVITO_DATA_DIR",
    str(PROJECT_DIR / "data")
)

os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
